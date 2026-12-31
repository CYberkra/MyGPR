"""Idempotent registration of the existing terrain display shader."""

_TERRAIN_SHADER = 'mygprTerrain'


def _register_terrain_shader() -> None:
    """注册自定义地形着色器（幂等）。

    pyqtgraph 内置 'shaded' 的光照方向为 (1,-1,-1)，朝上的地表
    dot(normal, light) 恒为负 → 只剩 0.2 环境光，地形渲成近全黑。
    这里改为顶光 (0.35,-0.35,0.87) + abs() 双面受光 + 0.45 环境光。
    """
    from pyqtgraph.opengl import shaders
    if _TERRAIN_SHADER in shaders.ShaderProgram.names:
        return
    shaders.ShaderProgram(_TERRAIN_SHADER, [
        shaders.VertexShader("""
            uniform mat4 u_mvp;
            uniform mat3 u_normal;
            attribute vec4 a_position;
            attribute vec3 a_normal;
            attribute vec4 a_color;
            varying vec4 v_color;
            varying vec3 v_normal;
            void main() {
                v_normal = normalize(u_normal * a_normal);
                v_color = a_color;
                gl_Position = u_mvp * a_position;
            }
        """),
        shaders.FragmentShader("""
            #ifdef GL_ES
            precision mediump float;
            #endif
            varying vec4 v_color;
            varying vec3 v_normal;
            void main() {
                vec3 n = normalize(v_normal);
                float p = abs(dot(n, normalize(vec3(0.35, -0.35, 0.87))));
                vec3 rgb = v_color.rgb * (0.55 + 0.45 * p);
                gl_FragColor = vec4(rgb, v_color.a);
            }
        """)])
