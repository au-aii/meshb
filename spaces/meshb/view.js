(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.MeshbView = api;
})(globalThis, function () {
  "use strict";
  // matplotlib の viridis 256色。知覚的に均一で、色覚の違いや白黒印刷でも明るさの順序が保たれる。
  const HEX =
    "44015444025645045745055946075a46085c460a5d460b5e470d60470e6147106347116447136548146748166848176948186a481a6c481b6d481c6e481d6f481f70482071482173482374482475482576482677482878482979472a7a472c7a472d7b472e7c472f7d46307e46327e46337f463480453581453781453882443983443a83443b84433d84433e85423f854240864241864142874144874045884046883f47883f48893e49893e4a893e4c8a3d4d8a3d4e8a3c4f8a3c508b3b518b3b528b3a538b3a548c39558c39568c38588c38598c375a8c375b8d365c8d365d8d355e8d355f8d34608d34618d33628d33638d32648e32658e31668e31678e31688e30698e306a8e2f6b8e2f6c8e2e6d8e2e6e8e2e6f8e2d708e2d718e2c718e2c728e2c738e2b748e2b758e2a768e2a778e2a788e29798e297a8e297b8e287c8e287d8e277e8e277f8e27808e26818e26828e26828e25838e25848e25858e24868e24878e23888e23898e238a8d228b8d228c8d228d8d218e8d218f8d21908d21918c20928c20928c20938c1f948c1f958b1f968b1f978b1f988b1f998a1f9a8a1e9b8a1e9c891e9d891f9e891f9f881fa0881fa1881fa1871fa28720a38620a48621a58521a68522a78522a88423a98324aa8325ab8225ac8226ad8127ad8128ae8029af7f2ab07f2cb17e2db27d2eb37c2fb47c31b57b32b67a34b67935b77937b87838b9773aba763bbb753dbc743fbc7340bd7242be7144bf7046c06f48c16e4ac16d4cc26c4ec36b50c46a52c56954c56856c66758c7655ac8645cc8635ec96260ca6063cb5f65cb5e67cc5c69cd5b6ccd5a6ece5870cf5773d05675d05477d1537ad1517cd2507fd34e81d34d84d44b86d54989d5488bd6468ed64590d74393d74195d84098d83e9bd93c9dd93ba0da39a2da37a5db36a8db34aadc32addc30b0dd2fb2dd2db5de2bb8de29bade28bddf26c0df25c2df23c5e021c8e020cae11fcde11dd0e11cd2e21bd5e21ad8e219dae319dde318dfe318e2e418e5e419e7e419eae51aece51befe51cf1e51df4e61ef6e620f8e621fbe723fde725";
  const LUT = new Uint8Array(768);
  for (let i = 0; i < 768; i++)
    LUT[i] = parseInt(HEX.slice(2 * i, 2 * i + 2), 16);
  const LOW = -2,
    HIGH = 1;
  function colorIndex(v) {
    return Math.round(255 * Math.max(0, Math.min((v - LOW) / (HIGH - LOW), 1)));
  }
  function rgb(i) {
    return `rgb(${LUT[3 * i]},${LUT[3 * i + 1]},${LUT[3 * i + 2]})`;
  }

  function fillHoles(field, mask, dims) {
    const [nz, ny, nx] = dims,
      plane = ny * nx,
      out = Float32Array.from(field);
    for (let z = 0; z < nz; z++) {
      const o = z * plane,
        known = mask.slice(o, o + plane);
      let pending = [];
      for (let j = 0; j < plane; j++) if (!known[j]) pending.push(j);
      while (pending.length) {
        const ready = [];
        for (const j of pending) {
          const ix = j % nx,
            iy = (j - ix) / nx,
            nb = [];
          if (ix > 0 && known[j - 1]) nb.push(j - 1);
          if (ix < nx - 1 && known[j + 1]) nb.push(j + 1);
          if (iy > 0 && known[j - nx]) nb.push(j - nx);
          if (iy < ny - 1 && known[j + nx]) nb.push(j + nx);
          if (nb.length)
            ready.push([j, nb.reduce((s, q) => s + out[o + q], 0) / nb.length]);
        }
        if (!ready.length) break;
        for (const [j, v] of ready) {
          out[o + j] = v;
          known[j] = 1;
        }
        pending = pending.filter((j) => !known[j]);
      }
    }
    return out;
  }

  function sampleSlice(data, dims, z, gx, gy) {
    const [, ny, nx] = dims;
    gx = Math.max(0, Math.min(gx, nx - 1));
    gy = Math.max(0, Math.min(gy, ny - 1));
    const ix = Math.min(Math.floor(gx), nx - 2),
      iy = Math.min(Math.floor(gy), ny - 2),
      fx = gx - ix,
      fy = gy - iy,
      k = (z * ny + iy) * nx + ix;
    return (
      (data[k] * (1 - fx) + data[k + 1] * fx) * (1 - fy) +
      (data[k + nx] * (1 - fx) + data[k + nx + 1] * fx) * fy
    );
  }

  function draw2d(ctx, w, h, preview, display, z, smooth, holes) {
    const [, ny, nx] = preview.dims;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, w, h);
    if (smooth) {
      const image = ctx.createImageData(w, h),
        d = image.data;
      for (let py = 0; py < h; py++) {
        const gy = ny - ((py + 0.5) * ny) / h - 0.5;
        for (let px = 0; px < w; px++) {
          const c =
              3 *
              colorIndex(
                sampleSlice(
                  display,
                  preview.dims,
                  z,
                  ((px + 0.5) * nx) / w - 0.5,
                  gy,
                ),
              ),
            p = 4 * (py * w + px);
          d[p] = LUT[c];
          d[p + 1] = LUT[c + 1];
          d[p + 2] = LUT[c + 2];
          d[p + 3] = 255;
        }
      }
      ctx.putImageData(image, 0, 0);
    } else
      for (let iy = 0; iy < ny; iy++)
        for (let ix = 0; ix < nx; ix++) {
          const k = (z * ny + iy) * nx + ix;
          if (!preview.mask[k]) continue;
          ctx.fillStyle = rgb(colorIndex(preview.field[k]));
          ctx.fillRect(
            (ix * w) / nx,
            h - ((iy + 1) * h) / ny,
            w / nx + 0.5,
            h / ny + 0.5,
          );
        }
    ctx.strokeStyle = "#111";
    ctx.lineWidth = 3;
    ctx.strokeRect(1.5, 1.5, w - 3, h - 3);
    holes.forEach((c) => {
      ctx.beginPath();
      ctx.arc((c.cx * w) / 2, h - c.cy * h, (c.r * w) / 2, 0, 2 * Math.PI);
      ctx.fillStyle = "#fff";
      ctx.fill();
      ctx.stroke();
    });
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(3, 0);
    ctx.lineTo(3, h);
    ctx.stroke();
  }

  const VS = `#version 300 es
in vec3 a_pos;in vec3 a_nrm;uniform mat4 u_mvp;uniform float u_ez;out vec3 v_pos;out vec3 v_nrm;
void main(){v_pos=a_pos;v_nrm=a_nrm;gl_Position=u_mvp*vec4(a_pos.xy,a_pos.z*u_ez,1.);}`;
  const FS = `#version 300 es
precision highp float;precision highp sampler3D;
in vec3 v_pos;in vec3 v_nrm;uniform sampler3D u_field;uniform sampler2D u_lut;uniform vec3 u_holes[2];uniform bool u_cut;uniform vec4 u_color;out vec4 o;
void main(){
 if(u_cut)for(int i=0;i<2;i++){vec2 d=v_pos.xy-u_holes[i].xy;if(dot(d,d)<u_holes[i].z*u_holes[i].z)discard;}
 if(u_color.a>0.){o=u_color;return;}
 float t=texture(u_field,v_pos/vec3(2.,1.,.4)).r;
 vec3 c=texture(u_lut,vec2((t*255.+.5)/256.,.5)).rgb;
 o=vec4(c*(.86+.14*abs(dot(normalize(v_nrm),normalize(vec3(.3,.5,1.))))),1.);
}`;
  const INK = [0.07, 0.07, 0.07, 1],
    GRAY = [0.62, 0.62, 0.62, 1],
    SUPPORT = [0.2, 0.2, 0.2, 1],
    VIEWS = {
      surface: { yaw: -0.55, pitch: -0.5, dist: 3.9 },
      slices: { yaw: -0.35, pitch: -1.1, dist: 4.8 },
    },
    SEGMENTS = 96;
  function mul(a, b) {
    const o = new Float32Array(16);
    for (let i = 0; i < 4; i++)
      for (let j = 0; j < 4; j++) {
        let s = 0;
        for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k];
        o[i * 4 + j] = s;
      }
    return o;
  }
  const translate = (x, y, z) =>
    new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]);
  const rotateX = (a) => {
    const c = Math.cos(a),
      s = Math.sin(a);
    return new Float32Array([1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]);
  };
  const rotateY = (a) => {
    const c = Math.cos(a),
      s = Math.sin(a);
    return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]);
  };
  const perspective = (fovy, aspect, near, far) => {
    const t = 1 / Math.tan(fovy / 2);
    return new Float32Array([
      t / aspect,
      0,
      0,
      0,
      0,
      t,
      0,
      0,
      0,
      0,
      (far + near) / (near - far),
      -1,
      0,
      0,
      (2 * far * near) / (near - far),
      0,
    ]);
  };

  function build(o) {
    const v = [],
      groups = [],
      [nz] = o.dims,
      T = 0.4;
    let group;
    const begin = (lines, cut, color) => {
      group = { lines, cut, color, first: v.length / 6 };
    };
    const end = () => {
      group.count = v.length / 6 - group.first;
      if (group.count) groups.push(group);
    };
    const point = (p, n = [0, 0, 1]) =>
      v.push(p[0], p[1], p[2], n[0], n[1], n[2]);
    const quad = (a, b, c, d, n) =>
      [a, b, c, a, c, d].forEach((p) => point(p, n));
    const line = (a, b) => {
      point(a);
      point(b);
    };
    const rim = (c, z) => {
      for (let i = 0; i < SEGMENTS; i++) {
        const a = (2 * Math.PI * i) / SEGMENTS,
          b = (2 * Math.PI * (i + 1)) / SEGMENTS;
        line(
          [c.cx + c.r * Math.cos(a), c.cy + c.r * Math.sin(a), z],
          [c.cx + c.r * Math.cos(b), c.cy + c.r * Math.sin(b), z],
        );
      }
    };
    const outline = (z) => {
      const c = [
        [0, 0, z],
        [2, 0, z],
        [2, 1, z],
        [0, 1, z],
      ];
      for (let i = 0; i < 4; i++) line(c[i], c[(i + 1) % 4]);
    };
    const plane = (z) =>
      quad([0, 0, z], [2, 0, z], [2, 1, z], [0, 1, z], [0, 0, 1]);
    const box = () => {
      outline(0);
      outline(T);
      [
        [0, 0],
        [2, 0],
        [2, 1],
        [0, 1],
      ].forEach(([x, y]) => line([x, y, 0], [x, y, T]));
    };
    if (o.mode === "slices") {
      const levels = [...new Set([0, o.z, nz - 1])].sort((a, b) => a - b),
        zc = (iz) => ((iz + 0.5) * T) / nz;
      begin(false, true, null);
      levels.forEach((iz) => plane(zc(iz)));
      end();
      begin(true, false, GRAY);
      box();
      levels
        .filter((iz) => iz !== o.z)
        .forEach((iz) => {
          outline(zc(iz));
          o.holes.forEach((c) => rim(c, zc(iz)));
        });
      end();
      begin(true, false, INK);
      outline(zc(o.z));
      o.holes.forEach((c) => rim(c, zc(o.z)));
      end();
    } else {
      begin(false, false, SUPPORT);
      const [x0, x1, y0, y1, z0, z1] = [
        -0.04,
        -0.012,
        -0.04,
        1.04,
        -0.04,
        T + 0.04,
      ];
      quad([x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [0, 0, -1]);
      quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1]);
      quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [0, -1, 0]);
      quad([x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1], [0, 1, 0]);
      quad([x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1], [-1, 0, 0]);
      quad([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], [1, 0, 0]);
      end();
      begin(false, true, null);
      plane(0);
      plane(T);
      end();
      begin(false, false, null);
      quad([0, 0, 0], [0, 1, 0], [0, 1, T], [0, 0, T], [-1, 0, 0]);
      quad([2, 0, 0], [2, 1, 0], [2, 1, T], [2, 0, T], [1, 0, 0]);
      quad([0, 0, 0], [2, 0, 0], [2, 0, T], [0, 0, T], [0, -1, 0]);
      quad([0, 1, 0], [2, 1, 0], [2, 1, T], [0, 1, T], [0, 1, 0]);
      o.holes.forEach((c) => {
        for (let i = 0; i < SEGMENTS; i++) {
          const a = (2 * Math.PI * i) / SEGMENTS,
            b = (2 * Math.PI * (i + 1)) / SEGMENTS,
            m = (a + b) / 2,
            p = (t) => [c.cx + c.r * Math.cos(t), c.cy + c.r * Math.sin(t)];
          quad(
            [...p(a), 0],
            [...p(b), 0],
            [...p(b), T],
            [...p(a), T],
            [Math.cos(m), Math.sin(m), 0],
          );
        }
      });
      end();
      begin(true, false, INK);
      box();
      o.holes.forEach((c) => {
        rim(c, 0);
        rim(c, T);
      });
      const z = ((o.z + 0.5) * T) / nz;
      [
        [0, 0],
        [2, 0],
        [2, 1],
        [0, 1],
        [0, 0],
      ].reduce((a, b) => {
        line([...a, z], [...b, z]);
        return b;
      });
      end();
    }
    return {
      vertices: new Float32Array(v),
      groups,
      ez: o.mode === "slices" ? 3 : 1,
    };
  }

  function viewer(canvas) {
    const gl = canvas.getContext("webgl2", {
      antialias: true,
      preserveDrawingBuffer: true,
    });
    if (!gl) return null;
    const shader = (type, source) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, source);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
        throw Error(gl.getShaderInfoLog(s));
      return s;
    };
    const program = gl.createProgram();
    gl.attachShader(program, shader(gl.VERTEX_SHADER, VS));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, FS));
    gl.bindAttribLocation(program, 0, "a_pos");
    gl.bindAttribLocation(program, 1, "a_nrm");
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS))
      throw Error(gl.getProgramInfoLog(program));
    const u = {};
    [
      "u_mvp",
      "u_ez",
      "u_field",
      "u_lut",
      "u_holes",
      "u_cut",
      "u_color",
    ].forEach((name) => (u[name] = gl.getUniformLocation(program, name)));
    const vao = gl.createVertexArray(),
      buffer = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const texture = (unit, target) => {
      const t = gl.createTexture();
      gl.activeTexture(unit);
      gl.bindTexture(target, t);
      [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R].forEach((p) =>
        gl.texParameteri(target, p, gl.CLAMP_TO_EDGE),
      );
      return t;
    };
    texture(gl.TEXTURE1, gl.TEXTURE_2D);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGB8,
      256,
      1,
      0,
      gl.RGB,
      gl.UNSIGNED_BYTE,
      LUT,
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    texture(gl.TEXTURE0, gl.TEXTURE_3D);
    let scene = null,
      uploaded = null,
      mode = "surface",
      yaw = VIEWS[mode].yaw,
      pitch = VIEWS[mode].pitch,
      drag = null,
      frame = 0;
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(render);
    };
    function render() {
      frame = 0;
      const dpr = Math.min(globalThis.devicePixelRatio || 1, 2),
        w = Math.round(canvas.clientWidth * dpr),
        h = Math.round(canvas.clientHeight * dpr);
      if (!w || !h) return;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
      gl.clearColor(0.98, 0.98, 0.98, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      if (!scene) return;
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(1, 1);
      gl.useProgram(program);
      gl.bindVertexArray(vao);
      const mvp = mul(
        perspective(0.5, w / h, 0.1, 50),
        mul(
          translate(0, 0, -VIEWS[mode].dist),
          mul(
            rotateX(pitch),
            mul(rotateY(yaw), translate(-1, -0.5, -0.2 * scene.ez)),
          ),
        ),
      );
      gl.uniformMatrix4fv(u.u_mvp, false, mvp);
      gl.uniform1f(u.u_ez, scene.ez);
      gl.uniform1i(u.u_field, 0);
      gl.uniform1i(u.u_lut, 1);
      gl.uniform3fv(u.u_holes, scene.holes);
      for (const g of scene.groups) {
        gl.uniform1i(u.u_cut, g.cut ? 1 : 0);
        gl.uniform4fv(u.u_color, g.color || [0, 0, 0, 0]);
        gl.drawArrays(g.lines ? gl.LINES : gl.TRIANGLES, g.first, g.count);
      }
    }
    function set(o) {
      if (!o) {
        scene = null;
        schedule();
        return;
      }
      if (o.mode !== mode) {
        mode = o.mode;
        reset();
      }
      const [nz, ny, nx] = o.dims;
      gl.activeTexture(gl.TEXTURE0);
      if (o.display !== uploaded) {
        const data = new Uint8Array(o.display.length);
        for (let k = 0; k < data.length; k++)
          data[k] = colorIndex(o.display[k]);
        gl.texImage3D(
          gl.TEXTURE_3D,
          0,
          gl.R8,
          nx,
          ny,
          nz,
          0,
          gl.RED,
          gl.UNSIGNED_BYTE,
          data,
        );
        uploaded = o.display;
      }
      const filter = o.smooth ? gl.LINEAR : gl.NEAREST;
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, filter);
      const built = build(o);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, built.vertices, gl.DYNAMIC_DRAW);
      scene = {
        groups: built.groups,
        ez: built.ez,
        holes: new Float32Array(o.holes.flatMap((c) => [c.cx, c.cy, c.r])),
      };
      schedule();
    }
    function reset() {
      ({ yaw, pitch } = VIEWS[mode]);
      schedule();
    }
    const turn = (dx, dy) => {
      yaw += dx;
      pitch = Math.max(-1.55, Math.min(1.55, pitch + dy));
      schedule();
    };
    canvas.addEventListener("pointerdown", (e) => {
      drag = [e.clientX, e.clientY];
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      turn((e.clientX - drag[0]) * 0.007, (e.clientY - drag[1]) * 0.007);
      drag = [e.clientX, e.clientY];
    });
    ["pointerup", "pointercancel"].forEach((name) =>
      canvas.addEventListener(name, () => {
        drag = null;
      }),
    );
    canvas.addEventListener("keydown", (e) => {
      const step = {
        ArrowLeft: [-0.1, 0],
        ArrowRight: [0.1, 0],
        ArrowUp: [0, -0.1],
        ArrowDown: [0, 0.1],
      }[e.key];
      if (!step) return;
      e.preventDefault();
      turn(...step);
    });
    globalThis.addEventListener("resize", schedule);
    return { set, reset };
  }

  return {
    LUT,
    colorIndex,
    rgb,
    fillHoles,
    sampleSlice,
    draw2d,
    build,
    viewer,
  };
});
