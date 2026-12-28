"""Generic image-textured regular surface for the Qt/OpenGL preview.

The mesh and imagery are separate: the original image is a texture, not
vertex colours. The fallback is the previous CPU-coloured surface.
"""
from __future__ import annotations

import logging

import numpy as np
from PIL import Image

_LOGGER = logging.getLogger(__name__)
_MAX_TEXTURE_DIMENSION = 4096
_SHADER_NAME = "mygprImageSurface"


def build_image_atlas(tiles, tile_range, qpx, qpy, shape, *, tile_px=256, max_size=_MAX_TEXTURE_DIMENSION):
    """Pack complete RGB tiles and normalized UVs; missing tiles use the existing fallback."""
    if not tiles or tile_px <= 0 or max_size <= 0:
        return None
    x0, x1, y0, y1 = map(int, tile_range)
    width, height = (x1 - x0 + 1) * tile_px, (y1 - y0 + 1) * tile_px
    if width <= 0 or height <= 0 or width * height > 96 * tile_px * tile_px:
        return None
    atlas = np.empty((height, width, 3), dtype=np.uint8)
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            source = tiles.get((tx, ty))
            if source is None:
                return None
            block = np.asarray(source)
            if block.ndim != 3 or block.shape[:2] != (tile_px, tile_px) or block.shape[2] < 3:
                return None
            if not np.isfinite(block[..., :3]).all():
                return None
            row, col = (ty - y0) * tile_px, (tx - x0) * tile_px
            atlas[row:row + tile_px, col:col + tile_px] = np.clip(block[..., :3], 0, 255).astype(np.uint8)
    uv = np.stack(((np.asarray(qpx) - x0 * tile_px) / width,
                   (np.asarray(qpy) - y0 * tile_px) / height), axis=-1)
    if uv.size != int(np.prod(shape)) * 2 or not np.isfinite(uv).all():
        return None
    if np.any((uv < 0.0) | (uv > 1.0)):
        return None
    # Texture dimensions are bounded independently of surface resolution.
    scale = min(1.0, max_size / max(width, height))
    if scale < 1.0:
        atlas = np.asarray(Image.fromarray(atlas).resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.LANCZOS))
    return np.ascontiguousarray(atlas), np.ascontiguousarray(uv.reshape((*shape, 2)), dtype=np.float32)


def _register_shader():
    from pyqtgraph.opengl import shaders

    if _SHADER_NAME in shaders.ShaderProgram.names:
        return
    # a_color carries floating-point UV. Using
    # the surface's existing VBO avoids adding another mesh or drawing pass.
    shaders.ShaderProgram(_SHADER_NAME, [
        shaders.VertexShader("""
            uniform mat4 u_mvp;
            uniform mat3 u_normal;
            attribute vec3 a_normal;
            attribute vec4 a_position;
            attribute vec4 a_color;
            varying vec2 v_uv;
            varying vec3 v_normal;
            void main() {
                v_uv = a_color.xy;
                v_normal = normalize(u_normal * a_normal);
                gl_Position = u_mvp * a_position;
            }
        """),
        shaders.FragmentShader("""
            #ifdef GL_ES
            precision mediump float;
            #endif
            uniform sampler2D u_image;
            varying vec2 v_uv;
            varying vec3 v_normal;
            void main() {
                vec3 rgb = texture2D(u_image, v_uv).rgb;
                float p = abs(dot(normalize(v_normal), normalize(vec3(0.35, -0.35, 0.87))));
                gl_FragColor = vec4(rgb * (0.55 + 0.45 * p), 1.0);
            }
        """)
    ])


def _configure_anisotropy(texture, requested, texture_type, gl_api):
    """Best effort: retain trilinear filtering on unsupported OpenGL drivers."""
    if requested <= 1.0:
        return 1.0
    try:
        if not texture_type.hasFeature(texture_type.Feature.AnisotropicFiltering):
            return 1.0
        # GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, also the core enum.
        limit = float(gl_api.glGetFloatv(0x84FF))
        if not np.isfinite(limit) or limit < 1.0:
            return 1.0
        value = min(float(requested), limit)
        texture.setMaximumAnisotropy(value)
        return float(texture.maximumAnisotropy())
    except (RuntimeError, ValueError, TypeError, AttributeError):
        _LOGGER.debug("Anisotropic filtering unavailable; retaining trilinear sampling", exc_info=True)
        return 1.0


def make_textured_surface(*, gl, x, y, z, uv, image, fallback_colors, fallback_shader,
                          anisotropy=8.0):
    """Create a lazily-uploaded texture surface, with a reliable colour-only fallback."""
    from OpenGL import GL
    from OpenGL.error import Error as GLError
    from PyQt6.QtGui import QImage
    from PyQt6.QtOpenGL import QOpenGLTexture
    _register_shader()

    channels = np.ones(z.shape + (4,), dtype=np.float32)
    channels[..., :2] = uv
    # MeshData expects (number of vertices, 4), including after indexed repaint.
    channels = np.ascontiguousarray(channels.reshape(-1, 4))
    fallback_colors = np.ascontiguousarray(fallback_colors.reshape(-1, 4))
    image = np.ascontiguousarray(image, dtype=np.uint8)

    class TexturedSurface(gl.GLSurfacePlotItem):
        def __init__(self):
            super().__init__(x=x, y=y, z=z, colors=channels, shader=_SHADER_NAME,
                             smooth=True, computeNormals=True)
            self._image_texture = None
            self._image_disabled = False
            self.texture_anisotropy = 1.0

        def release_image_texture(self):
            texture, self._image_texture = self._image_texture, None
            if texture is not None:
                texture.destroy()

        def _use_fallback(self):
            try:
                self.release_image_texture()
            except (RuntimeError, GLError):
                _LOGGER.warning('Texture release during fallback failed', exc_info=True)
            self._image_disabled = True
            self.opts["computeNormals"] = True
            self.setShader(fallback_shader)
            self.setData(colors=fallback_colors)
            self.meshDataChanged()

        def paint(self):
            if self._image_disabled:
                return super().paint()
            try:
                if self._image_texture is None:
                    h, w = image.shape[:2]
                    qimage = QImage(image.data, w, h, image.strides[0],
                                    QImage.Format.Format_RGB888).copy()
                    tex = QOpenGLTexture(qimage, QOpenGLTexture.MipMapGeneration.GenerateMipMaps)
                    self._image_texture = tex
                    if not tex.isCreated():
                        raise RuntimeError("OpenGL image texture creation failed")
                    tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
                    tex.setMinificationFilter(QOpenGLTexture.Filter.LinearMipMapLinear)
                    tex.setMagnificationFilter(QOpenGLTexture.Filter.Linear)
                    self.texture_anisotropy = _configure_anisotropy(tex, anisotropy, QOpenGLTexture, GL)
                previous = int(GL.glGetIntegerv(GL.GL_ACTIVE_TEXTURE))
                GL.glActiveTexture(GL.GL_TEXTURE0)
                previous_binding = int(GL.glGetIntegerv(GL.GL_TEXTURE_BINDING_2D))
                try:
                    self._image_texture.bind()
                    return super().paint()
                finally:
                    GL.glBindTexture(GL.GL_TEXTURE_2D, previous_binding)
                    GL.glActiveTexture(previous)
            except (RuntimeError, ValueError, TypeError, GLError):
                _LOGGER.warning("Image texture unavailable; using vertex-colour fallback", exc_info=True)
                self._use_fallback()
                return super().paint()

    return TexturedSurface()

def add_image_atlas(payload, tiles, bounds, qpx, qpy, shape):
    """Use only complete existing image tiles; the vertex-colour path stays intact."""
    try:
        result = build_image_atlas(tiles, bounds, qpx, qpy, shape)
        if result is not None:
            payload['image_atlas'], payload['image_uv'] = result
    except (ValueError, TypeError, OverflowError, OSError, MemoryError):
        _LOGGER.warning('Image atlas unavailable; retaining vertex colours', exc_info=True)


def create_surface(gl, x, y, z, colors, payload, imagery_on, shader):
    """Choose a texture or the original surface without changing its geometry."""
    from OpenGL.error import Error as GLError
    atlas = payload.get('image_atlas') if imagery_on else None
    uv = payload.get('image_uv')
    if atlas is not None and uv is not None:
        try:
            return make_textured_surface(
                gl=gl, x=x, y=y, z=z, uv=np.ascontiguousarray(uv.transpose(1, 0, 2)),
                image=atlas, fallback_colors=colors, fallback_shader=shader)
        except (RuntimeError, ValueError, TypeError, ImportError, GLError):
            _LOGGER.warning('Image texture initialization failed; retaining vertex colours', exc_info=True)
    return gl.GLSurfacePlotItem(x=x, y=y, z=z, colors=np.ascontiguousarray(colors.reshape(-1, 4)),
                                shader=shader, smooth=True)


def release_surface_texture(view, surface):
    """Release an uploaded texture in the owning context, before scene removal."""
    release = getattr(surface, 'release_image_texture', None)
    if release is None or not view.isValid():
        return
    from OpenGL.error import Error as GLError
    from PyQt6.QtGui import QOpenGLContext
    previous = QOpenGLContext.currentContext()
    previous_surface = previous.surface() if previous is not None else None
    view.makeCurrent()
    try:
        release()
    except (RuntimeError, GLError):
        _LOGGER.warning('Image texture release failed', exc_info=True)
    finally:
        if previous is not view.context():
            view.doneCurrent()
            if previous is not None and previous_surface is not None:
                previous.makeCurrent(previous_surface)
