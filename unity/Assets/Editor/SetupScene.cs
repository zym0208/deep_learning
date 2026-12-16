using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class SetupScene
{
    const string ScenePath = "Assets/Scenes/HandPlayer.unity";

    public static void Run()
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
        var go = new GameObject("HandPlayer");
        var player = go.AddComponent<HandMotionPlayer>();
        player.fileName = "dummy.hmotion";
        System.IO.Directory.CreateDirectory("Assets/Scenes");
        EditorSceneManager.SaveScene(scene, ScenePath);
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
        AssetDatabase.SaveAssets();
        Debug.Log("[SetupScene] saved " + ScenePath);
    }
}

// Opens the HandPlayer scene when the editor starts with an empty/untitled scene.
[InitializeOnLoad]
static class OpenHandPlayerOnStartup
{
    static OpenHandPlayerOnStartup()
    {
        if (Application.isBatchMode) return;
        EditorApplication.delayCall += () =>
        {
            var active = EditorSceneManager.GetActiveScene();
            if (string.IsNullOrEmpty(active.path) && System.IO.File.Exists(SetupSceneOpenPath))
                EditorSceneManager.OpenScene(SetupSceneOpenPath);
        };
    }
    const string SetupSceneOpenPath = "Assets/Scenes/HandPlayer.unity";
}
