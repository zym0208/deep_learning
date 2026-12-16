using UnityEngine;

// Visual continuation of MANO's open wrist. Never feeds into pose or key matching.
public sealed class ConcertSleeve : MonoBehaviour {
    public HandMotionPlayer player;
    public bool right;
    static readonly int[] ring={78,79,108,120,119,117,118,122,38,92,234,239,279,215,214,121};
    const int N=40;
    static readonly float[] Y={.015f,.011f,.006f,-.009f,-.011f,-.014f,-.018f,-.022f,-.030f,-.16f,-.42f,-.8f};
    static readonly float[] R={.031f,.046f,.047f,.047f,.048f,.048f,.048f,.048f,.051f,.060f,.079f,.1f};
    Mesh mesh; Vector3[] v=new Vector3[N*Y.Length];
    void Start(){
        mesh=gameObject.AddComponent<MeshFilter>().mesh=new Mesh();
        mesh.MarkDynamic();mesh.vertices=v;mesh.subMeshCount=3;
        var mats=new Material[3];
        for(int k=0;k<3;k++){
            mats[k]=new Material(Shader.Find("Standard"));
            mats[k].color=k==0?new Color(.066f,.144f,.20f):k==1?new Color(.89f,.88f,.78f):new Color(.79f,.55f,.26f);
            mats[k].SetFloat("_Glossiness",k==2?.55f:.18f);
            var triangles=new System.Collections.Generic.List<int>();
            for(int j=0;j<Y.Length-1;j++){
                if((j<4?1:j==5?2:0)!=k)continue;
                for(int i=0;i<N;i++){
                    int a=j*N+i,b=j*N+(i+1)%N;
                    triangles.AddRange(new[]{a,b,a+N,b,b+N,a+N});
                }
            }
            mesh.SetTriangles(triangles,k);
        }
        gameObject.AddComponent<MeshRenderer>().sharedMaterials=mats;
    }
    void LateUpdate(){
        if(player==null||player.FrameCount==0)return;
        var pts=player.GetVertices(right,player.CurrentFrame);
        if(pts==null||pts.Length!=778)return;
        var c=Vector3.zero; foreach(int i in ring)c+=pts[i]; c/=ring.Length;
        var dir=new Vector3(Mathf.Clamp((right?.21f:-.21f)-c.x,-.4f,.4f),-1f,-.15f).normalized;
        var x=Vector3.Cross(Vector3.forward,dir).normalized;
        var z=Vector3.Cross(dir,x);
        for(int j=0;j<Y.Length;j++) for(int i=0;i<N;i++){
            float a=2*Mathf.PI*i/N;
            v[j*N+i]=c-dir*Y[j]+R[j]*(Mathf.Cos(a)*x+.83f*Mathf.Sin(a)*z);
        }
        mesh.vertices=v;mesh.RecalculateNormals();mesh.RecalculateBounds();
    }
    void OnDestroy(){if(mesh)Destroy(mesh);}
}
