using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class RenderFrame
{
    // Batch check: load the scene + a .hmotion (env HM_FILE, default mano_hands.hmotion), dress the stage,
    // render frames 0/60/120 to D:\ClaudeWork\render_<HM_TAG>_f<frame>.png.
    public static void Run()
    {
        EditorSceneManager.OpenScene("Assets/Scenes/HandPlayer.unity");
        var player = Object.FindObjectOfType<HandMotionPlayer>();
        player.fileName = System.Environment.GetEnvironmentVariable("HM_FILE") ?? "mano_hands.hmotion";
        var tag = System.Environment.GetEnvironmentVariable("HM_TAG") ?? "mano";
        player.handMaterial = PianoStage.SkinMaterial();
        player.Load(Path.Combine(Application.streamingAssetsPath, player.fileName));
        var cam = Camera.main;
        PianoStage.SetupCameraAndLight(cam);
        if (System.Environment.GetEnvironmentVariable("HM_CAM") == "oblique")
        {   // front-right, from above: the view where finger pitch is easiest to see
            cam.transform.position = new Vector3(0.38f, 0.22f, -0.42f);
            cam.transform.LookAt(new Vector3(0.02f, -0.05f, 0.02f));
        }
        player.ShowFrame(0);
        PianoStage.BuildKeyboard(player);
        foreach (int f in new[] { 0, 60, 120 })
        {
            if (f >= player.FrameCount) break;
            player.ShowFrame(f);
            Save(cam, Path.Combine(@"D:\ClaudeWork", $"render_{tag}_f{f}.png"));
        }
        Debug.Log($"[RenderFrame] {player.fileName}: frames={player.FrameCount} fps={player.Fps}");
    }

    static void Save(Camera cam, string path)
    {
        var rt = new RenderTexture(1280, 720, 24) { antiAliasing = 4 };
        cam.targetTexture = rt;
        cam.Render();
        RenderTexture.active = rt;
        var tex = new Texture2D(1280, 720, TextureFormat.RGB24, false);
        tex.ReadPixels(new Rect(0, 0, 1280, 720), 0, 0);
        tex.Apply();
        cam.targetTexture = null;
        RenderTexture.active = null;
        File.WriteAllBytes(path, tex.EncodeToPNG());
    }
}
