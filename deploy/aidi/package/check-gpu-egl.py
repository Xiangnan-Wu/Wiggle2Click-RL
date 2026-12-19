import ctypes as c
import sys

expected_count, gpu = map(int, sys.argv[1:])
egl = c.CDLL("libEGL.so.1")
egl.eglGetProcAddress.argtypes = [c.c_char_p]
egl.eglGetProcAddress.restype = c.c_void_p


def extension(name, result, *args):
    address = egl.eglGetProcAddress(name.encode())
    if not address:
        raise SystemExit(f"Unavailable EGL extension: {name}")
    return c.CFUNCTYPE(result, *args)(address)


query = extension("eglQueryDevicesEXT", c.c_uint, c.c_int, c.POINTER(c.c_void_p), c.POINTER(c.c_int))
devices, count = (c.c_void_p * 32)(), c.c_int()
if not query(len(devices), devices, c.byref(count)) or count.value < expected_count:
    raise SystemExit(f"Only {count.value} NVIDIA EGL devices; expected {expected_count}")

display_for_device = extension("eglGetPlatformDisplayEXT", c.c_void_p, c.c_uint, c.c_void_p, c.c_void_p)
display = display_for_device(0x313F, devices[gpu], None)  # EGL_PLATFORM_DEVICE_EXT
egl.eglInitialize.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p]
if not display or not egl.eglInitialize(display, None, None):
    raise SystemExit(f"Cannot initialize NVIDIA EGL device {gpu}: EGL error {egl.eglGetError():#x}")
egl.eglQueryString.argtypes = [c.c_void_p, c.c_int]
egl.eglQueryString.restype = c.c_char_p
vendor = egl.eglQueryString(display, 0x3053)  # EGL_VENDOR
egl.eglTerminate.argtypes = [c.c_void_p]
egl.eglTerminate(display)
if not vendor or b"NVIDIA" not in vendor:
    raise SystemExit(f"Unexpected EGL vendor for device {gpu}: {vendor!r}")
print(f"NVIDIA_EGL_OK: devices={count.value}, gpu={gpu}, vendor={vendor.decode()}")
