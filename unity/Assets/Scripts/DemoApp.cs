// Demo app for people without any background: pick a song, press Play, watch the 3D hands play it.
// Starts itself when StreamingAssets/demo/library.json exists.
//
//   Examples      songs prepared in advance (library.json): real performance vs the AI model,
//                 piano keys light up from the MIDI, big "key hit rate" number.
//   My music pick an mp3/wav; the local generator (config.json "generator") turns it into
//                 hand motion + notes on this PC's GPU, then it plays like the prepared songs.
//
// Generator protocol: <generator> "<audio file>" "<output folder>", prints lines
//   PROGRESS <0..1> <message>      and finally      DONE
// and writes <output folder>/song.json (same fields as a library entry, paths relative to it).
using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.Networking;
using Debug = UnityEngine.Debug;

public class DemoApp : MonoBehaviour
{
    [Serializable] public class Song { public string title, subtitle, audio, gt, ai, notes, ours; [NonSerialized] public string dir; }
    [Serializable] class Library { public Song[] songs; }
    [Serializable] class Config { public string modelName = "AI model"; public string generator = ""; public string userDir = ""; }

    HandMotionPlayer _player;
    Config _cfg = new Config();
    readonly List<Song> _songs = new List<Song>(), _mine = new List<Song>();
    Song _current;
    int _tab;                       // 0 = prepared songs, 1 = my music
    bool _showAi = true, _slow;
    MidiKeyboard _keys;
    string _message = "";
    Vector2 _scroll;

    // live generation
    Process _proc;
    float _genProgress; string _genText = ""; bool _genDone, _genFailed; string _genOut;
    readonly Queue<string> _lines = new Queue<string>();

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void AutoStart()
    {
        if (!File.Exists(Path.Combine(Application.streamingAssetsPath, "demo", "library.json"))) return;
        var p = FindObjectOfType<HandMotionPlayer>();
        if (p == null || FindObjectOfType<DemoApp>() != null) return;
        new GameObject("DemoApp").AddComponent<DemoApp>()._player = p;
    }

    void Awake()
    {
        var demo = Path.Combine(Application.streamingAssetsPath, "demo");
        var cfgPath = Path.Combine(demo, "config.json");
        if (File.Exists(cfgPath)) _cfg = JsonUtility.FromJson<Config>(File.ReadAllText(cfgPath));
        var lib = JsonUtility.FromJson<Library>(File.ReadAllText(Path.Combine(demo, "library.json")));
        foreach (var s in lib.songs ?? new Song[0]) { s.dir = demo; _songs.Add(s); }
        LoadMine();
        Screen.SetResolution(Mathf.Max(1280, Screen.currentResolution.width * 3 / 4),
                             Mathf.Max(720, Screen.currentResolution.height * 3 / 4), FullScreenMode.Windowed);
    }

    string UserDir => string.IsNullOrEmpty(_cfg.userDir)
        ? Path.Combine(Application.persistentDataPath, "my_music") : _cfg.userDir;

    void LoadMine()
    {
        _mine.Clear();
        if (!Directory.Exists(UserDir)) return;
        foreach (var d in Directory.GetDirectories(UserDir))
        {
            var f = Path.Combine(d, "song.json");
            if (!File.Exists(f)) continue;
            var s = JsonUtility.FromJson<Song>(File.ReadAllText(f)); s.dir = d; _mine.Add(s);
        }
        _mine.Sort((a, b) => string.Compare(b.dir, a.dir, StringComparison.Ordinal));   // newest first
    }

    IEnumerator Start()
    {
        _player.pianoPlane = true; _player.flipWinding = true;
        _player.showGUI = false;
        if (_player.audioSource == null) _player.audioSource = _player.gameObject.AddComponent<AudioSource>();
        _player.loop = false;
        foreach(bool rh in new[]{true,false}){
            var go=new GameObject("Concert sleeve");go.transform.SetParent(_player.transform,false);
            var sleeve=go.AddComponent<ConcertSleeve>();sleeve.player=_player;sleeve.right=rh;
        }
        foreach (var k in FindObjectsOfType<MidiKeyboard>()) Destroy(k);
        if (_songs.Count > 0) yield return Open(_songs[0], false);
        // test hook: PianoHandsDemo.exe -shot <png> [-shotsong n] [-shottab 1]  -> play 3 s, screenshot, quit
        var args = Environment.GetCommandLineArgs();
        int i = Array.IndexOf(args, "-shot");
        if (i >= 0 && i + 1 < args.Length)
        {
            int gi=Array.IndexOf(args,"-generateAudio");
            if(gi>=0 && gi+1<args.Length){
                _tab=1; GenerateFile(args[gi+1]);
                while(_proc!=null) yield return null;
                if(_genFailed) {Debug.LogError(_genText);Application.Quit(1);yield break;}
                yield return new WaitForSeconds(.3f);
            }
            if (Array.IndexOf(args,"-generated")>=0 && _mine.Count>0) { _tab=1; yield return Open(_mine[0],false); }
            int j = Array.IndexOf(args, "-shotsong"); if (j >= 0) yield return Open(_songs[int.Parse(args[j + 1])], false);
            if (Array.IndexOf(args, "-shottab") >= 0) _tab = 1;
            if (Array.IndexOf(args,"-s2c")>=0) { _useOurs=false; ApplyVersion(); }
            _player.Play(); yield return new WaitForSeconds(2.7f);
            ScreenCapture.CaptureScreenshot(args[i + 1]); yield return new WaitForSeconds(1f);
            Application.Quit();
        }
    }

    string Full(Song s, string rel) => string.IsNullOrEmpty(rel) ? null : Path.IsPathRooted(rel) ? rel : Path.Combine(s.dir, rel);

    IEnumerator Open(Song s, bool play)
    {
        _current = s;
        _message = "Loading " + s.title + " …";
        AudioClip clip = null;
        var audio = Full(s, s.audio);
        if (audio != null && File.Exists(audio))
        {
            var type = audio.EndsWith(".mp3", StringComparison.OrdinalIgnoreCase) ? AudioType.MPEG
                     : audio.EndsWith(".ogg", StringComparison.OrdinalIgnoreCase) ? AudioType.OGGVORBIS : AudioType.WAV;
            using (var req = UnityWebRequestMultimedia.GetAudioClip(new Uri(audio).AbsoluteUri, type))
            {
                yield return req.SendWebRequest();
                if (req.result == UnityWebRequest.Result.Success) clip = DownloadHandlerAudioClip.GetContent(req);
                else Debug.LogWarning("[DemoApp] audio: " + req.error);
            }
        }
        // ground truth first (the keyboard is fitted on version 0), AI second
        var files = new List<string>();
        if (Full(s, s.gt) != null) files.Add(Full(s, s.gt));
        if (Full(s, s.ai) != null) files.Add(Full(s, s.ai));
        if (!string.IsNullOrEmpty(s.ours)) files.Add(Full(s,s.ours));
        try { _player.LoadClip(files.ToArray(), clip); }
        catch (Exception e) { _message = "Load failed. " + e.Message; Debug.LogException(e); yield break; }
        _useOurs = _player.VariantCount==3;
        _showAi = true;
        ApplyVersion();
        if (_keys != null) Destroy(_keys);
        _keys = null;
        var notes = Full(s, s.notes);
        if (notes != null && File.Exists(notes))
        {
            _keys = gameObject.AddComponent<MidiKeyboard>();
            _keys.player = _player; _keys.notesFile = notes; _keys.showGUI = false; _keys.fitVariant = 0;
        }
        _message = "";
        yield return null;           // hand meshes exist now
        yield return null;
        FrameCamera();
        if (play) _player.Play();
    }

    // Camera draws only the area right of the song list and above the control bar; frame both hands in it.
    void FrameCamera()
    {
        var cam = Camera.main; if (cam == null) return;
        float l = 330f / Screen.width, b = 96f / Screen.height;
        cam.rect = new Rect(l, b, 1 - l, 1 - b);
        var bounds = new Bounds(_player.transform.position, Vector3.zero);
        foreach (var r in _player.GetComponentsInChildren<MeshRenderer>())
            if (r.name.EndsWith("Hand")) bounds.Encapsulate(r.bounds);
        float size = Mathf.Max(bounds.size.x, 0.25f);
        var bed=_player.transform.Find("MidiKeyboard/Key bed");
        if(bed!=null) {
            var bb=bed.GetComponent<Renderer>().bounds;
            bounds.center=bb.center+new Vector3(0,-0.047f,-.03f);
            size=Mathf.Max(.3f,bb.size.x*.635f);
        }
        var orbit = cam.GetComponent<OrbitCamera>();
        var dir = new Vector3(0f, -0.64f, -1f);
        float dist = size * 0.5f / Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad) / cam.aspect * 1.75f + 0.065f;
        if (orbit != null) orbit.Frame(bounds.center, dir, dist);
        else { cam.transform.position = bounds.center + dir.normalized * dist; cam.transform.LookAt(bounds.center); }
    }

    int _lastW, _lastH;
    void LateUpdate()
    {
        if (Screen.width != _lastW || Screen.height != _lastH) { _lastW = Screen.width; _lastH = Screen.height; if (_current != null) FrameCamera(); }
    }

    bool HasGt => _current != null && !string.IsNullOrEmpty(_current.gt) && !string.IsNullOrEmpty(_current.ai);

    bool _useOurs;
    void ApplyVersion() { if (_player.VariantCount > 1) _player.SetVariant(_showAi ? (_useOurs ? 2 : 1) : 0); }

    // ------------------------------------------------------------ live generation

    void Generate()
    {
        var file = OpenFileDialog();
        GenerateFile(file);
    }
    void GenerateFile(string file)
    {
        if (string.IsNullOrEmpty(file)) return;
        if (string.IsNullOrEmpty(_cfg.generator) || !File.Exists(_cfg.generator))
        {
            _genFailed = true; _genText = "Generator unavailable on this computer."; return;
        }
        _genOut = Path.Combine(UserDir, DateTime.Now.ToString("yyyyMMdd_HHmmss"));
        Directory.CreateDirectory(_genOut);
        _genProgress = 0; _genDone = _genFailed = false; _genText = "Preparing …";
        var psi = new ProcessStartInfo(@"D:/PianoDemo/py/Scripts/python.exe", $"\"{file}\" \"{_genOut}\"")
        {
            UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = System.Text.Encoding.UTF8, WorkingDirectory = Path.GetDirectoryName(_cfg.generator)
        };
        psi.Arguments = "-X utf8 -u \"" + _cfg.generator + "\" " + psi.Arguments;
        _proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
        _proc.OutputDataReceived += (o, e) => { if (e.Data != null) lock (_lines) _lines.Enqueue(e.Data); };
        _proc.ErrorDataReceived += (o, e) => { if (e.Data != null) lock (_lines) _lines.Enqueue("LOG " + e.Data); };
        try { _proc.Start(); _proc.BeginOutputReadLine(); _proc.BeginErrorReadLine(); }
        catch (Exception e) { _genFailed = true; _genText = "Generator unavailable. " + e.Message; _proc = null; }
    }

    // Mouse drags that start on the panels do not turn the camera (OrbitCamera reads this).
    public static bool BlockMouse;
    bool _dragFromUi;

    void Update()
    {
        var mp = Input.mousePosition;
        bool overUi = mp.x < 330 || mp.y < 96 || (mp.x > Screen.width - 260 && mp.y > Screen.height - 200);
        bool anyDown = Input.GetMouseButton(0) || Input.GetMouseButton(1) || Input.GetMouseButton(2);
        if (Input.GetMouseButtonDown(0) || Input.GetMouseButtonDown(1) || Input.GetMouseButtonDown(2)) _dragFromUi = overUi;
        BlockMouse = anyDown ? _dragFromUi : overUi;
        lock (_lines)
            while (_lines.Count > 0)
            {
                var l = _lines.Dequeue();
                if (l.StartsWith("PROGRESS "))
                {
                    var parts = l.Split(new[] { ' ' }, 3);
                    float.TryParse(parts[1], System.Globalization.NumberStyles.Float,
                                   System.Globalization.CultureInfo.InvariantCulture, out _genProgress);
                    if (parts.Length > 2) _genText = parts[2];
                }
                else if (l.StartsWith("DONE")) _genDone = true;
                else if (l.StartsWith("ERROR ")) { _genFailed = true; _genText = l.Substring(6); }
                if(l.StartsWith("LOG sampling loop time step:")) {
                    int end=l.IndexOf('%');
                    if(end>3 && int.TryParse(l.Substring(end-3,3).Trim(),out int percent))
                       _genText="Denoising this passage  "+percent+"%";
                }
                Debug.Log("[generator] " + l);
            }
        if (_proc != null && _proc.HasExited)
        {
            if (_genDone && File.Exists(Path.Combine(_genOut, "song.json")))
            {
                LoadMine();
                var s = _mine.Find(x => x.dir == _genOut);
                _genText = "Done"; _genProgress = 1;
                if (s != null) StartCoroutine(Open(s, true));
            }
            else if (!_genFailed) { _genFailed = true; _genText = "Generation failed. See log."; }
            _proc.Dispose(); _proc = null;
        }
    }

    void OnDestroy() { try { if (_proc != null && !_proc.HasExited) _proc.Kill(); } catch { } }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    class OpenFileName
    {
        public int structSize; public IntPtr dlgOwner, instance; public string filter, customFilter;
        public int maxCustFilter, filterIndex; public string file; public int maxFile; public string fileTitle;
        public int maxFileTitle; public string initialDir, title; public int flags; public short fileOffset, fileExtension;
        public string defExt; public IntPtr custData, hook; public string templateName; public IntPtr reservedPtr;
        public int reservedInt, flagsEx;
    }
    [DllImport("Comdlg32.dll", CharSet = CharSet.Unicode)] static extern bool GetOpenFileName([In, Out] OpenFileName ofn);

    static string OpenFileDialog()
    {
        var o = new OpenFileName();
        o.structSize = Marshal.SizeOf(o);
        o.filter = "Audio (mp3, wav, flac, m4a)\0*.mp3;*.wav;*.flac;*.m4a;*.ogg\0All files\0*.*\0\0";
        o.file = new string(new char[1024]); o.maxFile = o.file.Length;
        o.fileTitle = new string(new char[256]); o.maxFileTitle = o.fileTitle.Length;
        o.initialDir = Environment.GetFolderPath(Environment.SpecialFolder.MyMusic);
        o.title = "Choose a piano recording";
        o.flags = 0x00080000 | 0x00001000 | 0x00000800 | 0x00000008;   // explorer, file+path must exist, no chdir
        try { return GetOpenFileName(o) ? o.file.TrimEnd('\0') : null; }
        catch (Exception e) { Debug.LogException(e); return null; }
    }

    // ------------------------------------------------------------ UI

    Font _font;
    GUIStyle _title, _h, _text, _small, _card, _cardOn, _btn, _btnBig, _tabOn, _tabOff, _big, _panel;
    static readonly Color Accent = new Color(0.98f, 0.62f, 0.25f), Blue = new Color(0.33f, 0.6f, 0.98f);

    static Texture2D Tex(Color c) { var t = new Texture2D(1, 1); t.SetPixel(0, 0, c); t.Apply(); return t; }

    GUIStyle Style(int size, Color fg, Texture2D bg = null, TextAnchor a = TextAnchor.MiddleLeft, FontStyle fs = FontStyle.Normal)
    {
        var s = new GUIStyle { font = _font, fontSize = size, alignment = a, fontStyle = fs, wordWrap = true, richText = true };
        s.normal.textColor = s.hover.textColor = s.active.textColor = fg;
        if (bg != null) { s.normal.background = bg; s.padding = new RectOffset(14, 14, 8, 8); }
        return s;
    }

    void InitStyles()
    {
        if (_font != null) return;
        _font = Font.CreateDynamicFontFromOSFont(new[] { "Microsoft YaHei UI", "Microsoft YaHei", "SimHei", "Arial" }, 16);
        var fg = new Color(0.93f, 0.94f, 0.96f); var dim = new Color(0.62f, 0.66f, 0.72f);
        _panel = Style(14, fg, Tex(new Color(0.07f, 0.08f, 0.1f, 0.88f)));
        _title = Style(26, fg, null, TextAnchor.MiddleLeft, FontStyle.Bold);
        _h = Style(17, fg, null, TextAnchor.MiddleLeft, FontStyle.Bold);
        _text = Style(15, fg); _small = Style(13, dim);
        _card = Style(16, fg, Tex(new Color(0.15f, 0.16f, 0.2f)));
        _card.hover.background = Tex(new Color(0.2f, 0.22f, 0.27f));
        _cardOn = Style(16, Color.black, Tex(Accent)); _cardOn.hover.background = _cardOn.normal.background;
        _btn = Style(16, fg, Tex(new Color(0.2f, 0.22f, 0.27f)), TextAnchor.MiddleCenter);
        _btn.hover.background = Tex(new Color(0.28f, 0.3f, 0.36f));
        _btnBig = Style(20, Color.black, Tex(Accent), TextAnchor.MiddleCenter, FontStyle.Bold);
        _btnBig.hover.background = Tex(new Color(1f, 0.72f, 0.4f));
        _tabOn = Style(17, Color.black, Tex(Accent), TextAnchor.MiddleCenter, FontStyle.Bold);
        _tabOff = Style(17, fg, Tex(new Color(0.15f, 0.16f, 0.2f)), TextAnchor.MiddleCenter);
        _tabOff.hover.background = Tex(new Color(0.22f, 0.24f, 0.29f));
        _big = Style(44, Accent, null, TextAnchor.MiddleCenter, FontStyle.Bold);
    }

    void OnGUI()
    {
        InitStyles();
        float W = Screen.width, H = Screen.height, side = 330, bar = 96;

        // header
        GUI.Label(new Rect(side + 24, 14, 700, 40), "Playing by Ear", _title);
        GUI.Label(new Rect(side + 24, 50, 900, 24),
            "Drag to rotate. Scroll to zoom. Press F to return to the pianist’s view.", _small);

        // left panel: tabs + list
        GUI.Box(new Rect(0, 0, side, H), GUIContent.none, _panel);
        if (GUI.Button(new Rect(14, 16, 146, 44), "Examples", _tab == 0 ? _tabOn : _tabOff)) _tab = 0;
        if (GUI.Button(new Rect(168, 16, 148, 44), "My music", _tab == 1 ? _tabOn : _tabOff)) _tab = 1;
        if (_tab == 0) SongList(_songs, new Rect(14, 76, side - 28, H - 90));
        else MyMusic(new Rect(14, 76, side - 28, H - 90));

        // right: hit-rate card
        if (_keys != null && _keys.HitRates.Count > 0 && _current != null)
        {
            int v = Mathf.Clamp(_player.Variant, 0, _keys.HitRates.Count - 1);
            var r = new Rect(W - 250, 16, 234, 150);
            GUI.Box(r, GUIContent.none, _panel);
            GUI.Label(new Rect(r.x, r.y + 10, r.width, 24), "Key match rate", Style(16, new Color(0.8f, 0.82f, 0.86f), null, TextAnchor.MiddleCenter));
            GUI.Label(new Rect(r.x, r.y + 34, r.width, 60), $"{Mathf.RoundToInt(100 * _keys.HitRates[v])}%", _big);
            GUI.Label(new Rect(r.x + 12, r.y + 96, r.width - 24, 50),
                "Notes near a fingertip at onset", Style(12, new Color(0.62f, 0.66f, 0.72f), null, TextAnchor.UpperCenter));
        }
        // legend
        GUI.Label(new Rect(W - 250, 176, 240, 22), "<color=#F99E40>■</color> Right   <color=#5599FA>■</color> Left   <color=#E53030>■</color> Miss", _small);

        // bottom bar
        var b = new Rect(side, H - bar, W - side, bar);
        GUI.Box(b, GUIContent.none, _panel);
        float x = b.x + 20, y = b.y + 18;
        if (GUI.Button(new Rect(x, y, 120, 60), _player.IsPlaying ? "Pause" : "Play", _btnBig))
        { if (_player.IsPlaying) _player.Pause(); else { if (_player.Progress >= 0.999f) _player.Seek(0); _player.Play(); } }
        if (GUI.Button(new Rect(x + 132, y + 8, 84, 44), "Replay", _btn)) _player.Restart();
        // progress
        float px = x + 232, pw = Mathf.Max(120, b.xMax - px - (HasGt ? 470 : 200));
        GUI.Label(new Rect(px, y - 2, pw, 22), _current != null ? _current.title : "", _text);
        float t = GUI.HorizontalSlider(new Rect(px, y + 30, pw, 20), _player.Progress, 0f, 1f);
        if (Mathf.Abs(t - _player.Progress) > 0.002f) _player.Seek(t);
        GUI.Label(new Rect(px, y + 44, pw, 20),
            $"{_player.Progress * _player.Duration:0.0} / {_player.Duration:0.0} s", _small);
        float rx = px + pw + 20;
        if (GUI.Button(new Rect(rx, y + 8, 150, 44), _slow ? "Slow 0.5×" : "Normal 1×", _btn))
        {
            _slow = !_slow; _player.speed = _slow ? 0.5f : 1f;
            if (_player.IsPlaying) { _player.Pause(); _player.Play(); }
        }
        if (HasGt)
        {
            rx += 164;
            if (GUI.Button(new Rect(rx, y + 8, 100, 44), "Reference", !_showAi ? _tabOn : _tabOff)) { _showAi = false; ApplyVersion(); }
            if (GUI.Button(new Rect(rx + 104, y + 8, 72, 44), "S2C", _showAi && !_useOurs ? _tabOn : _tabOff)) { _showAi = true; _useOurs=false; ApplyVersion(); }
            if (_player.VariantCount==3 && GUI.Button(new Rect(rx + 180, y + 8, 88, 44), "HCAA", _showAi && _useOurs ? _tabOn : _tabOff)) { _showAi = true; _useOurs=true; ApplyVersion(); }
        }
        // what is on screen
        string who = _current == null ? "" : !HasGt ? $"Model 2 + HCAA   /   Estimated notes and keyboard fit"
                   : _showAi ? (_useOurs ? "Our model   /   Model 2 + HCAA" : "Pretrained S2C") : "Reference motion estimated from video";
        GUI.Label(new Rect(side + 24, 80, 900, 26), "<b>" + who + "</b>", Style(17, _showAi || !HasGt ? Accent : Blue));
        if (_message != "") GUI.Label(new Rect(side + 24, 108, 900, 26), _message, _text);
    }

    void SongList(List<Song> list, Rect r)
    {
        if (list.Count == 0) { GUI.Label(new Rect(r.x, r.y, r.width, 26), "No tracks yet.", _small); return; }
        float h = 74, total = list.Count * (h + 8);
        _scroll = GUI.BeginScrollView(r, _scroll, new Rect(0, 0, r.width - 18, total));
        for (int i = 0; i < list.Count; i++)
        {
            var s = list[i];
            var cr = new Rect(0, i * (h + 8), r.width - (total > r.height ? 18 : 0), h);
            if (GUI.Button(cr, GUIContent.none, s == _current ? _cardOn : _card)) StartCoroutine(Open(s, true));
            var c = s == _current ? Color.black : new Color(0.93f, 0.94f, 0.96f);
            GUI.Label(new Rect(cr.x + 14, cr.y + 8, cr.width - 28, 28), s.title, Style(17, c, null, TextAnchor.MiddleLeft, FontStyle.Bold));
            GUI.Label(new Rect(cr.x + 14, cr.y + 38, cr.width - 28, 26), s.subtitle ?? "",
                      Style(13, s == _current ? new Color(0.15f, 0.1f, 0.05f) : new Color(0.62f, 0.66f, 0.72f)));
        }
        GUI.EndScrollView();
    }

    void MyMusic(Rect r)
    {
        GUI.Label(new Rect(r.x, r.y, r.width, 64),
            "Select a piano recording. Motion generation requires the local model.", _small);
        bool busy = _proc != null;
        GUI.enabled = !busy;
        if (GUI.Button(new Rect(r.x, r.y + 70, r.width, 56), busy ? "Processing …" : "Open audio …", _btnBig)) Generate();
        GUI.enabled = true;
        float y = r.y + 136;
        if (busy || _genFailed || _genDone)
        {
            GUI.Label(new Rect(r.x, y, r.width, 40), _genText, _genFailed ? Style(14, new Color(1f, 0.45f, 0.4f)) : _text);
            if (busy)
            {
                GUI.Box(new Rect(r.x, y + 42, r.width, 10), GUIContent.none, _card);
                GUI.Box(new Rect(r.x, y + 42, r.width * Mathf.Clamp01(_genProgress), 10), GUIContent.none, _cardOn);
            }
            y += 64;
        }
        GUI.Label(new Rect(r.x, y, r.width, 26), "My clips", _h);
        SongList(_mine, new Rect(r.x, y + 32, r.width, r.yMax - y - 32));
    }
}
