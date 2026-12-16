// Scene dressing for the hand player: skin material, piano keyboard under the hands,
// dark background, soft light and a 3/4 camera view. Sets itself up automatically in Play mode
// for any scene that contains a HandMotionPlayer, so the scene file does not need to change.
using System.Collections;
using UnityEngine;

public class PianoStage : MonoBehaviour
{
    public HandMotionPlayer player;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void AutoSetup()
    {
        var p = FindObjectOfType<HandMotionPlayer>();
        if (p == null || FindObjectOfType<PianoStage>() != null) return;
        if (p.handMaterial == null) p.handMaterial = SkinMaterial();
        p.autoCamera = false;
        SetupCameraAndLight(Camera.main);
        new GameObject("PianoStage").AddComponent<PianoStage>().player = p;
    }

    IEnumerator Start()
    {
        yield return null;   // wait until HandMotionPlayer.Start has created the hand meshes
        if (FindObjectOfType<MidiKeyboard>() == null && FindObjectOfType<DemoApp>() == null) BuildKeyboard(player);   // MidiKeyboard draws its own keyboard
    }

    public static Material SkinMaterial()
    {
        var m = new Material(Shader.Find("Standard")) { name = "Skin" };
        m.color = new Color(0.83f, 0.60f, 0.49f);
        m.SetFloat("_Glossiness", 0.18f);
        return m;
    }

    public static void SetupCameraAndLight(Camera cam)
    {
        if (cam != null)
        {
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.052f, 0.088f, 0.122f);
            cam.nearClipPlane = 0.01f;
            cam.fieldOfView = 40f;
            cam.transform.position = new Vector3(0f, 0.30f, -0.40f);
            cam.transform.LookAt(new Vector3(0f, -0.05f, 0.03f));
        }
        foreach (var l in FindObjectsOfType<Light>())
            if (l.type == LightType.Directional)
            {
                l.transform.rotation = Quaternion.LookRotation(new Vector3(0.52f,-0.5f,1)); l.color=new Color(1f,0.94f,0.87f); l.shadowBias=0.012f; l.shadowNormalBias=0.18f; l.shadowNearPlane=0.03f;
                l.intensity = 0.83f;
                l.shadows = LightShadows.Soft;
                l.shadowStrength = 0.6f;
            }
        QualitySettings.shadowDistance=3f;
        QualitySettings.shadows=ShadowQuality.All;
        QualitySettings.shadowResolution=ShadowResolution.VeryHigh;
        QualitySettings.antiAliasing=4;
        var rim=new GameObject("Cool rim").AddComponent<Light>();
        rim.type=LightType.Directional; rim.color=new Color(0.65f,0.82f,1f); rim.intensity=0.45f;
        rim.transform.rotation=Quaternion.LookRotation(new Vector3(-1,1.3f,0.28f));
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.34f, 0.37f, 0.43f);
    }

    // White keys 23.5 mm wide, 150 mm long; black keys 13.7 mm wide, 95 mm long (real piano sizes).
    public static void BuildKeyboard(HandMotionPlayer p)
    {
        var b = new Bounds(p.transform.position, Vector3.zero);
        foreach (var r in p.GetComponentsInChildren<Renderer>()) b.Encapsulate(r.bounds);

        const float ww = 0.0235f, wl = 0.15f, wh = 0.022f, gap = 0.0008f;
        const float bw = 0.0137f, bl = 0.095f, bh = 0.012f;
        float top = b.min.y;                 // fingertips rest on the white keys
        float front = b.max.z - 0.075f;      // fingertips land about halfway along the keys
        const int whites = 36;               // C2..B6-ish, wider than both hands
        float x0 = -whites * ww / 2f;

        var root = new GameObject("Keyboard").transform;
        var white = Mat(new Color(0.95f, 0.94f, 0.91f), 0.55f);
        var black = Mat(new Color(0.05f, 0.05f, 0.06f), 0.75f);
        var body = Mat(new Color(0.07f, 0.06f, 0.06f), 0.6f);

        for (int i = 0; i < whites; i++)
        {
            Box(root, white, new Vector3(x0 + (i + 0.5f) * ww, top - wh / 2f, front + wl / 2f),
                new Vector3(ww - gap, wh, wl));
            int note = i % 7;                // 0=C 1=D 2=E 3=F 4=G 5=A 6=B
            if (note != 2 && note != 6 && i < whites - 1)
                Box(root, black, new Vector3(x0 + (i + 1) * ww, top + bh / 2f, front + wl - bl / 2f),
                    new Vector3(bw, bh, bl));
        }
        // case: back panel and key bed
        Box(root, body, new Vector3(0f, top + 0.02f, front + wl + 0.03f), new Vector3(whites * ww + 0.06f, 0.08f, 0.06f));
        Box(root, body, new Vector3(0f, top - wh - 0.015f, front + wl / 2f + 0.02f), new Vector3(whites * ww + 0.06f, 0.03f, wl + 0.08f));
    }

    static Material Mat(Color c, float gloss)
    {
        var m = new Material(Shader.Find("Standard")) { color = c };
        m.SetFloat("_Glossiness", gloss);
        return m;
    }

    static void Box(Transform parent, Material m, Vector3 pos, Vector3 size)
    {
        var go = GameObject.CreatePrimitive(PrimitiveType.Cube);
        Object.DestroyImmediate(go.GetComponent<Collider>());
        go.transform.SetParent(parent, false);
        go.transform.localPosition = pos;
        go.transform.localScale = size;
        go.GetComponent<Renderer>().sharedMaterial = m;
    }
}
