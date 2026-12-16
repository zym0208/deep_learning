using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class SetVariants
{
    // Batch: set HandPlayer's variant files from env HM_VARIANTS ("a.hmotion;b.hmotion") and save the scene.
    public static void Run()
    {
        var scene = EditorSceneManager.OpenScene("Assets/Scenes/HandPlayer.unity");
        var player = Object.FindObjectOfType<HandMotionPlayer>();
        var files = (System.Environment.GetEnvironmentVariable("HM_VARIANTS") ?? "").Split(';');
        player.variantFiles = files;
        player.fileName = files[0];
        EditorUtility.SetDirty(player);
        EditorSceneManager.SaveScene(scene);
        Debug.Log("[SetVariants] " + string.Join(", ", files));
    }
}
