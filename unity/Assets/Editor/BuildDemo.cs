// Batch build of the Windows demo:  Unity.exe -batchmode -quit -projectPath . -executeMethod BuildDemo.Build
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;
using UnityEngine.Rendering;

public static class BuildDemo
{
    public static void Build()
    {
        PlayerSettings.productName = "Playing by Ear";
        PlayerSettings.companyName = "KU Leuven DL project";
        PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
        PlayerSettings.resizableWindow = true;
        PlayerSettings.defaultScreenWidth = 1600;
        PlayerSettings.defaultScreenHeight = 900;
        PlayerSettings.runInBackground = true;
        PlayerSettings.SetApiCompatibilityLevel(BuildTargetGroup.Standalone, ApiCompatibilityLevel.NET_Unity_4_8);
        IncludeShader("Standard");
        var opts = new BuildPlayerOptions
        {
            scenes = new[] { "Assets/Scenes/HandPlayer.unity" },
            locationPathName = "D:/Embodied AI/output/PlayingByEar/Demo/PianoHandsDemo.exe",
            target = BuildTarget.StandaloneWindows64,
            options = BuildOptions.None
        };
        var r = BuildPipeline.BuildPlayer(opts);
        Debug.Log($"[BuildDemo] {r.summary.result}, {r.summary.totalSize / 1e6:F0} MB, {r.summary.totalErrors} errors");
        if (r.summary.result != BuildResult.Succeeded) EditorApplication.Exit(1);
    }

    // The scripts create materials with Shader.Find at run time; make sure the shader is in the build.
    static void IncludeShader(string name)
    {
        var shader = Shader.Find(name);
        var gs = AssetDatabase.LoadAssetAtPath<GraphicsSettings>("ProjectSettings/GraphicsSettings.asset");
        var so = new SerializedObject(gs);
        var list = so.FindProperty("m_AlwaysIncludedShaders");
        for (int i = 0; i < list.arraySize; i++)
            if (list.GetArrayElementAtIndex(i).objectReferenceValue == shader) return;
        list.InsertArrayElementAtIndex(list.arraySize);
        list.GetArrayElementAtIndex(list.arraySize - 1).objectReferenceValue = shader;
        so.ApplyModifiedProperties();
        AssetDatabase.SaveAssets();
    }
}
