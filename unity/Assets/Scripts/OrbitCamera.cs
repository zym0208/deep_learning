// Mouse camera for the Game view (Play mode). Attaches itself to Camera.main automatically.
//   Left or right drag = orbit around the hands, middle drag = pan, scroll = zoom, F = reset view.
using UnityEngine;
#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
using UnityEngine.InputSystem;
#endif

public class OrbitCamera : MonoBehaviour
{
    public Transform target;
    public float rotateSpeed = 0.3f;   // degrees per pixel
    public float zoomSpeed = 0.1f;
    public float minDistance = 0.1f, maxDistance = 5f;

    Vector3 _pivot;
    float _yaw, _pitch, _dist;
    bool _init;
    Vector3 _homePos; Quaternion _homeRot;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void AutoAttach()
    {
        var cam = Camera.main;
        if (cam != null && cam.GetComponent<OrbitCamera>() == null) cam.gameObject.AddComponent<OrbitCamera>();
    }

    // Demo app: look at a point from a direction and distance, and make that the home view (F).
    public void Frame(Vector3 pivot, Vector3 fromDir, float dist)
    {
        transform.position = pivot + fromDir.normalized * dist;
        transform.LookAt(pivot);
        _pivot = pivot; _dist = dist;
        var e = transform.rotation.eulerAngles;
        _yaw = e.y; _pitch = e.x > 180 ? e.x - 360 : e.x;
        _homePos = transform.position; _homeRot = transform.rotation;
        _init = true;
    }

    void InitFromCurrent()
    {
        if (target == null)
        {
            var p = FindObjectOfType<HandMotionPlayer>();
            if (p != null) target = p.transform;
        }
        _pivot = target != null ? target.position : transform.position + transform.forward;
        var off = transform.position - _pivot;
        _dist = Mathf.Max(off.magnitude, minDistance);
        var e = Quaternion.LookRotation(-off).eulerAngles;
        _yaw = e.y; _pitch = e.x > 180 ? e.x - 360 : e.x;
        _homePos = transform.position; _homeRot = transform.rotation;
        _init = true;
    }

    void LateUpdate()
    {
        if (!_init) { InitFromCurrent(); return; }   // first frame: let HandMotionPlayer place the camera

        Vector2 delta; float scroll; bool orbit, pan, reset;
#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
        var m = Mouse.current; var kb = Keyboard.current;
        if (m == null) return;
        delta = m.delta.ReadValue();
        scroll = m.scroll.ReadValue().y / 120f;
        orbit = m.leftButton.isPressed || m.rightButton.isPressed;
        pan = m.middleButton.isPressed;
        reset = kb != null && kb.fKey.wasPressedThisFrame;
#else
        delta = new Vector2(Input.GetAxis("Mouse X"), Input.GetAxis("Mouse Y")) * 10f;
        scroll = Input.mouseScrollDelta.y;
        orbit = Input.GetMouseButton(0) || Input.GetMouseButton(1);
        pan = Input.GetMouseButton(2);
        reset = Input.GetKeyDown(KeyCode.F);
#endif
        if (DemoApp.BlockMouse) { orbit = pan = false; scroll = 0; }
        if (reset) { transform.SetPositionAndRotation(_homePos, _homeRot); _init = false; return; }

        if (orbit)
        {
            _yaw += delta.x * rotateSpeed;
            _pitch = Mathf.Clamp(_pitch - delta.y * rotateSpeed, -89f, 89f);
        }
        if (pan)
        {
            float k = _dist * 0.002f;
            _pivot -= transform.right * delta.x * k + transform.up * delta.y * k;
        }
        if (Mathf.Abs(scroll) > 0.001f)
            _dist = Mathf.Clamp(_dist * (1f - scroll * zoomSpeed), minDistance, maxDistance);

        var rot = Quaternion.Euler(_pitch, _yaw, 0);
        transform.SetPositionAndRotation(_pivot - rot * Vector3.forward * _dist, rot);
    }
}
