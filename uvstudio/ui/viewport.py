"""Interaktive 3D-Vorschau (OpenGL 3.3 Core)."""
from __future__ import annotations

import ctypes
import math

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtOpenGLWidgets import QOpenGLWidget

MESH_VS = """#version 330 core
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNrm; layout(location=2) in vec2 aUV;
layout(location=3) in vec3 aCol; layout(location=4) in vec3 aBary; layout(location=5) in float aIsl;
uniform mat4 uMVP; uniform mat4 uView;
out vec3 vN; out vec2 vUV; out vec3 vCol; out vec3 vBary; flat out float vIsl; out vec3 vViewN;
void main(){ gl_Position = uMVP*vec4(aPos,1.0); vN=aNrm; vViewN = mat3(uView)*aNrm; vUV=aUV; vCol=aCol; vBary=aBary; vIsl=aIsl; }"""

MESH_FS = """#version 330 core
in vec3 vN; in vec2 vUV; in vec3 vCol; in vec3 vBary; flat in float vIsl; in vec3 vViewN;
uniform int uMode; uniform int uWire; uniform float uSel; uniform float uChecker; uniform int uHasUV;
out vec4 frag;
vec3 hash3(float n){ return fract(sin(vec3(n*12.9898, n*78.233, n*37.719))*43758.5453); }
void main(){
  vec3 n = normalize(vViewN); if(!gl_FrontFacing) n = -n;
  float key = max(dot(n, normalize(vec3(0.4,0.6,0.7))),0.0);
  float rim = pow(1.0-max(n.z,0.0), 3.0);
  float hemi = 0.5+0.5*n.y;
  vec3 base = vec3(0.72,0.74,0.78);
  if(uMode==1 && uHasUV==1){ vec2 c = floor(vUV*uChecker); float k = mod(c.x+c.y,2.0);
      vec3 a = mix(vec3(0.20,0.22,0.27), vec3(0.85,0.87,0.9), k);
      vec2 g = fract(vUV); base = mix(a, vec3(0.31,0.55,1.0), 0.18*step(0.5,g.x)*step(0.5,g.y)); }
  else if(uMode==2 && uHasUV==1){ base = vCol; }
  else if(uMode==3 && uHasUV==1){ base = 0.35+0.55*hash3(vIsl+1.0); }
  vec3 col = base*(0.28+0.22*hemi+0.62*key) + 0.12*rim;
  if(uSel>=0.0 && abs(vIsl-uSel)<0.5){ col = mix(col, vec3(0.31,0.55,1.0), 0.45); }
  if(uWire==1){ vec3 d = fwidth(vBary); vec3 a3 = smoothstep(vec3(0.0), d*1.2, vBary);
      float e = min(min(a3.x,a3.y),a3.z); col = mix(vec3(0.08,0.09,0.11), col, 0.35+0.65*e); }
  frag = vec4(pow(col, vec3(1.0/1.1)),1.0);
}"""

LINE_VS = """#version 330 core
layout(location=0) in vec3 aPos; uniform mat4 uMVP; void main(){ gl_Position = uMVP*vec4(aPos,1.0); }"""
LINE_GS = """#version 330 core
layout(lines) in; layout(triangle_strip, max_vertices=4) out; uniform vec2 uViewport; uniform float uWidth;
void main(){ vec4 p0=gl_in[0].gl_Position, p1=gl_in[1].gl_Position;
  vec2 s0=p0.xy/p0.w*uViewport, s1=p1.xy/p1.w*uViewport; vec2 d=normalize(s1-s0+1e-6); vec2 o=vec2(-d.y,d.x)*uWidth;
  gl_Position=p0+vec4(o/uViewport*p0.w,0,0); EmitVertex(); gl_Position=p0-vec4(o/uViewport*p0.w,0,0); EmitVertex();
  gl_Position=p1+vec4(o/uViewport*p1.w,0,0); EmitVertex(); gl_Position=p1-vec4(o/uViewport*p1.w,0,0); EmitVertex(); EndPrimitive(); }"""
LINE_FS = """#version 330 core
uniform vec4 uColor; out vec4 frag; void main(){ frag=uColor; }"""


def _compile(vs, fs, gs=None):
    prog = GL.glCreateProgram()
    shaders = []
    for src, kind in ((vs, GL.GL_VERTEX_SHADER), (fs, GL.GL_FRAGMENT_SHADER), (gs, GL.GL_GEOMETRY_SHADER)):
        if src is None:
            continue
        sh = GL.glCreateShader(kind)
        GL.glShaderSource(sh, src)
        GL.glCompileShader(sh)
        if not GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS):
            raise RuntimeError(GL.glGetShaderInfoLog(sh).decode())
        GL.glAttachShader(prog, sh)
        shaders.append(sh)
    GL.glLinkProgram(prog)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(prog).decode())
    for sh in shaders:
        GL.glDeleteShader(sh)
    return prog


def perspective(fovy, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy) / 2)
    m = np.zeros((4, 4), np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def look_at(eye, target, up):
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def smooth_normals(vertices, faces, angle=60.0):
    fn = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    vn = np.zeros_like(vertices)
    for c in range(3):
        np.add.at(vn, faces[:, c], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)
    fnn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    cn = vn[faces]  # (M,3,3)
    use_flat = np.einsum("mcj,mj->mc", cn, fnn) < math.cos(math.radians(angle))
    cn[use_flat] = np.repeat(fnn[:, None, :], 3, 1)[use_flat]
    return cn


class Viewport(QOpenGLWidget):
    facePicked = Signal(int)
    edgePicked = Signal(int, int)
    glError = Signal(str)

    MODES = ["Clay", "Checker", "Stretch", "Inseln"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(300, 240)
        self.mesh = None
        self.mode = 0
        self.wireframe = False
        self.show_seams = True
        self.seam_tool = False
        self.selected_island = -1
        self.checker_scale = 16.0
        self.yaw, self.pitch, self.dist = 35.0, 22.0, 3.0
        self.target = np.zeros(3, np.float32)
        self.radius = 1.0
        self._last = QPoint()
        self._press = QPoint()
        self._ready = False
        self._data = None
        self._seam_pts = np.zeros((0, 3), np.float32)
        self._dirty_mesh = self._dirty_seams = False
        self._has_uv = 0

    # ---------------- public API ----------------
    def set_mesh(self, mesh):
        self.mesh = mesh
        m = len(mesh.faces)
        pos = mesh.vertices[mesh.faces].reshape(-1, 3)
        nrm = smooth_normals(mesh.vertices, mesh.faces).reshape(-1, 3)
        bary = np.tile(np.eye(3), (m, 1))
        self._data = np.zeros((m * 3, 15), np.float32)
        self._data[:, 0:3] = pos
        self._data[:, 3:6] = nrm
        self._data[:, 9:12] = 0.7
        self._data[:, 12:15] = bary
        self._island = np.zeros(m * 3, np.float32)
        lo, hi = mesh.bounds()
        self.target = ((lo + hi) / 2).astype(np.float32)
        self.radius = float(np.linalg.norm(hi - lo) / 2) or 1.0
        self.dist = self.radius * 2.6
        self._has_uv = 0
        self._seam_pts = np.zeros((0, 3), np.float32)
        self.selected_island = -1
        self._dirty_mesh = self._dirty_seams = True
        self.update()

    def set_uv(self, layout, colors=None):
        if self._data is None:
            return
        # Bary-Spalten liegen auf 12:15; Inselindex teilen wir uns per eigener Spalte -> s. _upload
        self._data[:, 6:8] = layout.uv_coords[layout.uv_faces].reshape(-1, 2)
        if colors is not None:
            self._data[:, 9:12] = np.repeat(colors, 3, axis=0)
        self._island = np.repeat(layout.island_of_face, 3).astype(np.float32)
        self._has_uv = 1
        self._dirty_mesh = True
        self.update()

    def set_seams(self, edges):
        if self.mesh is None or edges is None or len(edges) == 0:
            self._seam_pts = np.zeros((0, 3), np.float32)
        else:
            self._seam_pts = self.mesh.vertices[np.asarray(edges).reshape(-1)].astype(np.float32)
        self._dirty_seams = True
        self.update()

    def set_mode(self, i):
        self.mode = i
        self.update()

    def frame(self):
        if self.mesh is not None:
            self.dist = self.radius * 2.6
            lo, hi = self.mesh.bounds()
            self.target = ((lo + hi) / 2).astype(np.float32)
            self.update()

    # ---------------- GL ----------------
    def initializeGL(self):
        try:
            self.prog = _compile(MESH_VS, MESH_FS)
            self.lprog = _compile(LINE_VS, LINE_FS, LINE_GS)
        except Exception as e:  # noqa: BLE001
            self.glError.emit(f"OpenGL-Shaderfehler: {e}")
            return
        self.vao = GL.glGenVertexArrays(1)
        self.vbo, self.ibo = GL.glGenBuffers(2)
        self.lvao = GL.glGenVertexArrays(1)
        self.lvbo = GL.glGenBuffers(1)
        self.gvao = GL.glGenVertexArrays(1)
        self.gvbo = GL.glGenBuffers(1)
        self._grid_n = 0
        self._ready = True
        self._n = 0
        self._ln = 0

    def _upload(self):
        d = self._data
        isl = getattr(self, "_island", None)
        if isl is None or len(isl) != len(d):
            isl = np.zeros(len(d), np.float32)
        buf = np.ascontiguousarray(np.hstack([d, isl[:, None]]).astype(np.float32))
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, buf.nbytes, buf, GL.GL_DYNAMIC_DRAW)
        stride = 16 * 4
        for loc, size, off in [(0, 3, 0), (1, 3, 3), (2, 2, 6), (3, 3, 9), (4, 3, 12), (5, 1, 15)]:
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, size, GL.GL_FLOAT, False, stride, ctypes.c_void_p(off * 4))
        GL.glBindVertexArray(0)
        self._n = len(buf)
        self._upload_grid()

    def _upload_grid(self):
        lo, hi = self.mesh.bounds()
        size = self.radius * 2
        step = 10 ** math.floor(math.log10(max(size, 1e-6) / 2))
        n = int(math.ceil(size * 1.5 / step))
        y = lo[1]
        c = self.target
        pts = []
        for i in range(-n, n + 1):
            pts += [(c[0] + i * step, y, c[2] - n * step), (c[0] + i * step, y, c[2] + n * step),
                    (c[0] - n * step, y, c[2] + i * step), (c[0] + n * step, y, c[2] + i * step)]
        g = np.asarray(pts, np.float32)
        self._bind_lines(self.gvao, self.gvbo, g)
        self._grid_n = len(g)

    def _bind_lines(self, vao, vbo, pts):
        GL.glBindVertexArray(vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
        data = np.ascontiguousarray(pts if len(pts) else np.zeros((2, 3), np.float32))
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_DYNAMIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 12, ctypes.c_void_p(0))
        GL.glBindVertexArray(0)

    def matrices(self):
        w, h = max(self.width(), 1), max(self.height(), 1)
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        eye = self.target + self.dist * np.array(
            [math.cos(pitch) * math.sin(yaw), math.sin(pitch), math.cos(pitch) * math.cos(yaw)], np.float32)
        view = look_at(eye.astype(np.float32), self.target.astype(np.float32), np.array([0, 1, 0], np.float32))
        proj = perspective(40.0, w / h, max(self.dist * 0.01, 1e-4), self.dist * 20 + self.radius * 4)
        return proj, view, eye

    def paintGL(self):
        GL.glClearColor(0.105, 0.115, 0.135, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        if not self._ready or self._data is None:
            return
        if self._dirty_mesh:
            self._upload()
            self._dirty_mesh = False
        if self._dirty_seams:
            self._bind_lines(self.lvao, self.lvbo, self._seam_pts)
            self._ln = len(self._seam_pts)
            self._dirty_seams = False
        GL.glEnable(GL.GL_DEPTH_TEST)
        proj, view, _ = self.matrices()
        mvp = (proj @ view).astype(np.float32)
        dpr = self.devicePixelRatioF()
        vp = np.array([self.width() * dpr / 2, self.height() * dpr / 2], np.float32)

        # Grid
        GL.glUseProgram(self.lprog)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self.lprog, "uMVP"), 1, GL.GL_TRUE, mvp)
        GL.glUniform2f(GL.glGetUniformLocation(self.lprog, "uViewport"), *vp)
        GL.glUniform1f(GL.glGetUniformLocation(self.lprog, "uWidth"), 0.6 * dpr)
        GL.glUniform4f(GL.glGetUniformLocation(self.lprog, "uColor"), 0.2, 0.22, 0.26, 1.0)
        GL.glBindVertexArray(self.gvao)
        GL.glDrawArrays(GL.GL_LINES, 0, self._grid_n)

        # Mesh
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(1.0, 1.0)
        GL.glUseProgram(self.prog)
        loc = lambda n: GL.glGetUniformLocation(self.prog, n)  # noqa: E731
        GL.glUniformMatrix4fv(loc("uMVP"), 1, GL.GL_TRUE, mvp)
        GL.glUniformMatrix4fv(loc("uView"), 1, GL.GL_TRUE, view)
        GL.glUniform1i(loc("uMode"), self.mode)
        GL.glUniform1i(loc("uWire"), int(self.wireframe))
        GL.glUniform1i(loc("uHasUV"), self._has_uv)
        GL.glUniform1f(loc("uSel"), float(self.selected_island))
        GL.glUniform1f(loc("uChecker"), self.checker_scale)
        GL.glBindVertexArray(self.vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, self._n)
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)

        # Seams
        if self.show_seams and self._ln:
            GL.glUseProgram(self.lprog)
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(self.lprog, "uMVP"), 1, GL.GL_TRUE, mvp)
            GL.glUniform2f(GL.glGetUniformLocation(self.lprog, "uViewport"), *vp)
            GL.glUniform1f(GL.glGetUniformLocation(self.lprog, "uWidth"), 1.4 * dpr)
            GL.glUniform4f(GL.glGetUniformLocation(self.lprog, "uColor"), 1.0, 0.36, 0.22, 1.0)
            GL.glDepthFunc(GL.GL_LEQUAL)
            GL.glBindVertexArray(self.lvao)
            GL.glDrawArrays(GL.GL_LINES, 0, self._ln)
            GL.glDepthFunc(GL.GL_LESS)
        GL.glBindVertexArray(0)

    # ---------------- Picking ----------------
    def pick(self, x, y):
        if self.mesh is None:
            return None
        proj, view, eye = self.matrices()
        w, h = max(self.width(), 1), max(self.height(), 1)
        ndc = np.array([2 * x / w - 1, 1 - 2 * y / h, 1, 1], np.float64)
        inv = np.linalg.inv((proj @ view).astype(np.float64))
        p = inv @ ndc
        p = p[:3] / p[3]
        d = p - eye
        d /= np.linalg.norm(d)
        v = self.mesh.vertices
        f = self.mesh.faces
        v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        e1, e2 = v1 - v0, v2 - v0
        pv = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, pv)
        ok = np.abs(det) > 1e-14
        inv_det = np.zeros_like(det)
        inv_det[ok] = 1.0 / det[ok]
        tv = eye - v0
        u = np.einsum("ij,ij->i", tv, pv) * inv_det
        qv = np.cross(tv, e1)
        vv = (qv @ d) * inv_det
        t = np.einsum("ij,ij->i", e2, qv) * inv_det
        hit = ok & (u >= 0) & (vv >= 0) & (u + vv <= 1) & (t > 0)
        if not hit.any():
            return None
        idx = np.nonzero(hit)[0]
        fi = int(idx[np.argmin(t[idx])])
        point = eye + d * t[fi]
        return fi, point

    def mousePressEvent(self, e):
        self._last = self._press = e.position().toPoint()

    def mouseReleaseEvent(self, e):
        pos = e.position().toPoint()
        if e.button() == Qt.LeftButton and (pos - self._press).manhattanLength() < 4:
            r = self.pick(pos.x(), pos.y())
            if r is None:
                if not self.seam_tool:
                    self.facePicked.emit(-1)
                return
            fi, point = r
            if self.seam_tool:
                tri = self.mesh.faces[fi]
                best, be = 1e30, None
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    pa, pb = self.mesh.vertices[tri[a]], self.mesh.vertices[tri[b]]
                    ab = pb - pa
                    tt = np.clip(np.dot(point - pa, ab) / max(np.dot(ab, ab), 1e-30), 0, 1)
                    dd = np.linalg.norm(pa + ab * tt - point)
                    if dd < best:
                        best, be = dd, (int(tri[a]), int(tri[b]))
                self.edgePicked.emit(*be)
            else:
                self.facePicked.emit(fi)

    def mouseMoveEvent(self, e):
        pos = e.position().toPoint()
        dx, dy = pos.x() - self._last.x(), pos.y() - self._last.y()
        self._last = pos
        btn = e.buttons()
        pan = btn & Qt.MiddleButton or (btn & Qt.LeftButton and e.modifiers() & Qt.ShiftModifier)
        if pan:
            _, view, _ = self.matrices()
            s = self.dist * 0.0018
            right, up = view[0, :3], view[1, :3]
            self.target = (self.target - right * dx * s + up * dy * s).astype(np.float32)
        elif btn & (Qt.LeftButton | Qt.RightButton):
            self.yaw -= dx * 0.4
            self.pitch = max(-89.0, min(89.0, self.pitch + dy * 0.4))
        else:
            return
        self.update()

    def wheelEvent(self, e):
        self.dist *= 0.88 if e.angleDelta().y() > 0 else 1 / 0.88
        self.update()

    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key_F:
            self.frame()
        elif k == Qt.Key_1:
            self.yaw, self.pitch = 0, 0
        elif k == Qt.Key_3:
            self.yaw, self.pitch = 90, 0
        elif k == Qt.Key_7:
            self.yaw, self.pitch = 0, 89
        else:
            return super().keyPressEvent(e)
        self.update()
