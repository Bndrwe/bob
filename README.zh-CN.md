# Bob

**专为 AI 智能体打造的 3D 建模、灯光与渲染引擎。** 单个 1.16 MB 文件，零依赖。

> **Bob 为 AI 智能体而生。** 你只需告诉智能体想要什么，它就会写一段简短的 Bob 脚本，根据 Bob 返回的检查结果自行纠错，最后把模型、图片或视频交给你。如果想手动编辑，直接用 Blender 或其他 3D 工具打开 Bob 生成的文件即可。

**[下载最新版本](https://github.com/bndrwe/bob/releases/latest)**，或[一行命令安装](#how-to-use-it)。如果你想支持 Bob 的后续开发，欢迎[请我喝杯咖啡](https://buymeacoffee.com/bndrw88)。关于安装配置与功能支持的常见问题，请参阅 [FAQ](docs/FAQ.md)。

- **小巧：** 单个 1,163,344 字节的静态二进制文件，无任何外部依赖。
- **极速：** 在 Bob 的 31 部件基准测试集中，速度最高可达 Blender 的 403 倍（平均 192 倍）、Sculta 的 2.5 倍（平均 1.8 倍）（详见[测试数据与限制](#benchmarks)）。即使对大型部件做大量布尔切除也依然飞快：在一个 384x192 的球体上执行 268 次重叠的陨石坑切除，大约 2 秒就能完成构建，且每个部件都是封闭水密的。
- **照片级真实感：** 内置 CPU 路径追踪渲染器，支持 HDRI 与物理天空、真实金属、玻璃、次表面散射、实拍贴图、景深和镜头特效。只需一行 `photo()`，就能把主体置于带窗光的室内并套用相机镜头。
- **角色动画：** 支持骨骼、行走循环、会自然摆动的头发与绑带，并可导出带命名动画片段的 GLB 文件，直接用于游戏引擎。
- **专为智能体设计：** 核心语法一屏就能看完（`bob spec`，约 1,000 个 token），且每个部件都会返回紧凑、便于智能体读取的检查结果（是否为封闭实体、孔洞数量、体积、尺寸、几乎相贴但未合并的部件等），让它能发现并自行修复错误。报错信息会给出行号、列号与修复建议，使用 `--preview` 无需完整渲染就能检查场景。批处理模式可在单次调用中构建多个模型或变体；通过 MCP 生成同一部件的 20 个变体时，单模型 token 消耗相比 20 次单独调用可降低约 70%。支持命令行直接运行，也可作为 [MCP 服务器](tools/mcp/README.md) 使用。

![Bob against Sculta and Blender](bench/results/figures/summary.png)

## 如何使用

你不需要学习 Bob，让你的智能体去学就行。

**1. 安装 Bob。** 将下面这段话发给你的编程智能体（Claude Code、Codex、Cursor，或任何具备终端执行能力的智能体）：

```
Install Bob from github.com/bndrwe/bob by running its installer: tools/install.sh on Linux or
macOS, tools/install.ps1 in PowerShell on Windows. Then run `bob spec` to learn the language.
```

它可在 Linux 和云端智能体中原生运行，在 macOS 和 Windows 上则通过 Docker 或 WSL 运行。如果你使用的是 Claude Desktop、Cursor 或其他 MCP 应用，安装脚本也会一并配置好 Bob 的 [MCP 服务器](tools/mcp/README.md)，并打印出需要添加的配置行。

**2. 用大白话说出你的需求。**

> 一只放在胡桃木桌上的白色陶瓷咖啡杯，柔和的晨光从窗户洒进来。以 1080p 渲染，并给我一个能在 Blender 里打开的 GLB 文件。

> 一个适配 25 mm 管材、带两个螺丝孔的墙面支架，导出为可以直接 3D 打印的 STL 文件。

> 镜头环绕一盏黄铜台灯旋转 5 秒，导出为循环播放的 GIF。

**3. 让智能体用 Bob 构建。** 智能体会写几行 Bob 脚本并运行。Bob 通常在毫秒级完成每个部件的构建，并逐一反馈体检结果：是否为封闭实体、包含几个独立部分、有几个通孔、体积与尺寸是多少，以及是否存在两个部件几乎相贴却未合并的情况。最后这项检查能抓出人眼往往要等渲染出图才会发现的问题：

```
warning: parts "mug" and "handle" almost touch (gap 0.0055); join them with add() or move one
- mug: F=98 WT=ok vol=0.167 bbox=[-0.4,-0.4,0]..[0.4,0.4,1]
- handle: F=290 WT=ok vol=0.005 bbox=[0.41,-0.05,0.2]..[0.64,0.05,0.8]
```

智能体读到提示后，将杯柄与杯身合为一体并重新运行：

```
- mug: F=400 WT=ok g=1 vol=0.172 bbox=[-0.4,-0.4,0]..[0.62,0.4,1]
```

现在变成了一个带有一个通孔（`g=1`，即杯柄形成的环孔）的完整实体。随后 Bob 会完成场景渲染。

**4. 获取成品文件。** 图片导出为 PNG，动画导出为 GIF 或视频，模型可导出为 GLB、STL、OBJ 或 3MF，直接用于 Blender、3D 打印机、游戏引擎或网页展示。

**实时预览。** 运行 `bob-live scene.pipe` 可在 Windows、Linux 和 macOS 上打开实时预览窗口，每次保存脚本都会自动刷新；加上 `--lan` 还可以在手机上同步查看（详见[实时预览](tools/live/README.md)）。

**5. 动动嘴就能修改。** 比如直接说“把杯子改成蓝色，杯柄再加粗一点”。智能体会修改脚本，Bob 通常不到一秒就能重新构建完成。如需手工精修，直接在 Blender 中打开 GLB 即可；Bob 的插件会连同材质、相机和灯光一起导入（详见[在其他工具中使用 Bob 的文件](#using-bobs-files-in-other-tools)）。

<details>
<summary><b>手动安装</b></summary>

在 Linux 或 macOS 上运行：

```sh
curl -fsSL https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.sh | sh
```

在 Windows 上，通过 PowerShell 运行：

```powershell
irm https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.ps1 | iex
```

Bob 是一个 64 位 Linux 程序（其编译器 Rattle 仅支持 x86-64 Linux 目标平台），而这恰好也是大多数智能体的运行环境：云端智能体、CI 和开发容器均可原生运行。在 Mac 上，安装脚本会通过 Docker（Docker Desktop、OrbStack 或 Colima）来运行它；在 Windows 上则通过 WSL 运行，因此 `bob` 在各平台上的使用体验完全一致。在 Apple Silicon 设备上，安装脚本会在 Docker 内通过 QEMU 运行 Bob，因为 Docker 默认的 Rosetta 转译会导致 Bob 产生错误结果（[#34](https://github.com/bndrwe/bob/issues/34)）。如果想在 Apple Silicon 上跳过 Docker，可以带上 `BOB_NATIVE=1` 运行安装脚本（`curl -fsSL .../tools/install.sh | BOB_NATIVE=1 sh`）：它会从源码编译实验性的 [Metal](tools/metal/README.md) 版本，需要安装 Rust 和 Xcode Command Line Tools，目前尚未经过充分验证；若未安装 Docker，脚本默认也会采用此方式。安装脚本还会把 `skills/bob/SKILL.md` 保存为 Claude Code 技能；若使用其他智能体，请将该文件放到对应智能体读取指令的目录中。

如需手动下载二进制文件，可从[最新版本发布页](https://github.com/bndrwe/bob/releases/latest)获取。`main` 分支上每次构建的新二进制文件都会保存在 [`dist/`](dist) 目录中，并自动作为 Release 发布。

```sh
curl -LO https://github.com/bndrwe/bob/releases/latest/download/bob-linux-x86_64
curl -LO https://github.com/bndrwe/bob/releases/latest/download/SHA256SUMS
sha256sum -c SHA256SUMS && chmod +x bob-linux-x86_64
```

</details>

<details>
<summary><b>自己编写脚本</b></summary>

`plate.pipe`：

```
plate = box(4.0, 2.0, 0.4)
  | bevel(vertical, 0.3, segs=6)
  | cut(cyl(0.5, 0.6, segs=64))
  | cut(cyl(0.25, 0.6, segs=48), at=[(1.4,0.5,0),(-1.4,0.5,0),(1.4,-0.5,0),(-1.4,-0.5,0)])
  | mat("steel", metallic=1, roughness=0.3)
light("area", at=(-3,-4,5), look=(0,0,0), power=900, size=3)
camera((4.2,-5.0,3.4), (0,0,0), fov=34)
render(size=(1280,720), spp=64)
```

```sh
bob eval --json --out plate.glb --render plate.png plate.pipe
bob spec        # the language; bob spec all for every topic
```

`panel = box(1) | inset(top, 0.1, depth=-0.2)` 会在顶面留出宽度为 0.1 的边框并向内凹陷。每个选中的面都会生成各自的边框；`depth` 为正值时内部区域凸起，省略 `depth` 则与原面齐平。可以按法线方向选择 `top`、`bottom`、`left`、`right`、`front`、`back` 或 `sides`，也可以直接使用 `all`。

更多场景示例请见 [examples/](examples)。

</details>

## 功能特性

- **建模：** 支持立方体、圆柱、圆锥、球体、圆环、旋转成型（revolve）、拉伸（extrude）、管状体、地形、渐开线直齿轮和螺纹；提供沿 3D 路径扫掠、截面放样、薄片加厚，以及适用于有机曲面的样条曲线和贝塞尔曲线（支持用 `resample` 等距重采样）；支持弯曲、扭转、锥化、沿曲线变形和晶格变形，以及实例化复制和 3D 文字。`join()` 可在不执行布尔运算的情况下直接合并网格（非常适合树木和枝叶场景），`group("arm/hand", [...], pivot=(x,y,z))` 可创建带关节枢轴原点的命名层级，让角色手臂在 Blender 或 three.js 中自然围绕肩部旋转。可用 `load()` 导入 OBJ 和 STL 网格。并集、差集与交集采用精确局部布尔运算并配有 BSP 兜底方案：若一次切除只触及大型部件的少数几个面，引擎只会重算这些面；同时 `cut([parts])` 或 `cut(part, at=[points])` 能够正确处理相互重叠的刀具切除。另支持倒角、抽壳、实体化、细分曲面、镜像、阵列及环形复制。
- **几何检查：** 每个部件都会报告是否水密、非流形边与边界边、独立壳体数、亏格（genus）、体积和包围盒，并定位漏洞或游离碎块的位置，帮助智能体自行发现并修复问题。加上 `--full` 还会输出顶点数、三角形数和表面积。
- **材质：** 颜色采用与 CSS 相同的 sRGB 空间，例如 `(0.8, 0.1, 0.1)` 或 `"#cc2222"`。提供类似 Principled 的 BSDF 着色模型（金属度、粗糙度、玻璃、清漆、丝绒光泽、自发光），具备能量守恒的粗糙金属、基于实测数据的金属边缘着色、拉丝金属（直线、同心圆或放射状）、用于表现污渍与指纹的不均匀光泽（`rough_var=`），以及适用于瓷器、大理石和蜡质的次表面散射。水体与磨砂玻璃同样遵循能量守恒，能让阳光穿透照亮底部地面并呈现水面波纹。内置丰富的程序化着色器（木材与木地板、大理石、砖墙、噪声、沃罗诺伊、水波纹、磨损与污垢等），并支持 HDR 或 PNG 实拍贴图：导入的 OBJ 会沿用自身 UV 承载颜色、粗糙度、法线和凹凸贴图，且在经历切除、合并、摆姿势并导出为 GLB 后依然完整保留；对于没有 UV 的网格，则会通过盒状投影自动贴图（可使用 `tools/totex.py` 转换实拍照片）。
- **实拍质感：** `photo()` 会一键布置带窗户的室内环境、对焦于主体的镜头以及胶片色调。木纹会顺应每个部件的走向，复制出的物体之间带有细微差异，边缘也会轻微倒圆（示例见 [breakfast_photo.pipe](examples/breakfast_photo.pipe)）；传入 `round=0`、`wear=0` 和 `vary=0` 可关闭这些效果。
- **灯光与渲染：** 支持点光源、聚光灯、圆形或矩形面光源及太阳光，单次调用即可布设成排灯光（`light(at=[...])`），同时支持 HDRI 和物理天空。多线程路径追踪器结合 BVH 加速结构与降噪器，可充分利用所有 CPU 核心，并支持景深、泛光、镜头特效以及 AgX 或 ACES 色调映射。可通过 `--size 1920x1080` 或 `render(size=(3840,2160))` 指定输出分辨率，最高可达 8192x4096 像素。`render(transparent=true)` 会输出带透明通道的 RGBA PNG 方便后期合成：隐藏地面与天空背景，但天空光仍会正常照亮模型。此外还提供实验性 GPU 版本——适用于 Windows 上 NVIDIA 显卡的 [CUDA/OptiX](tools/optix/README.md) 以及适用于 Apple Silicon 的 [Metal](tools/metal/README.md)，可渲染部分场景。
- **动画：** 场景中的任何元素都可以动起来，支持关键帧、运动路径和动态模糊；Bob 可输出 PNG 序列帧、循环 GIF、Y4M 视频或带动画的 GLB 文件（详见[下文](#animation)）。
- **角色系统：** 内置人形、鸟类、四足动物骨架并支持自定义骨架，提供姿态控制、脚部贴地锁定、自动蒙皮、现成动作（行走、奔跑、待机、跳跃、挥手、振翅），以及会随动作摆动的头发、耳朵和绑带。导出的 GLB 会包含蒙皮以及一个或多个命名动画片段（详见 `bob spec rig`、[walk_cycle.pipe](examples/walk_cycle.pipe)、[game_character.pipe](examples/game_character.pipe)）。
- **导出：** 生成紧凑的 GLB 文件，完整保留 PBR 材质、灯光与相机（位置与法线相同的角点会共享同一顶点，网格规模允许时自动采用 16 位索引，实拍贴图路径保存在材质 extras 字段中），同时支持 STL 和 OBJ。即使场景中只有相机和灯光，也能导出合法的 GLB 文件。

语言设计遵循 Sculta-Pipe（Sculta 原名 Forma）：凡是只用到 Bob 已支持操作与选项的 Sculta 脚本（包括颜色定义）均可原样运行。默认启用 `--strict` 严格模式；与 Sculta 一致，传入 `--no-strict` 后遇到自相交的 extrude2d 或 revolve 轮廓时会给出警告并继续构建，而不是直接报错拒绝。

## 动画

场景里的任何元素都可以运动：`render(frames=48, fps=24)` 会在每一帧重新执行脚本，并自动设置当前时间 `t`（单位：秒）与帧号 `frame`，因此只需加上 `| rot(0, 0, 90 * t)` 就能让部件旋转。`--render clip.gif` 会导出循环 GIF，`clip.y4m` 会导出视频（可用 `ffmpeg -i clip.y4m clip.mp4` 转码），`f.png` 则会输出带编号的序列帧（详见 `bob spec anim`）。

## 在其他工具中使用 Bob 的文件

- **Blender、three.js、Unity、Unreal、Godot：** 请使用 GLB 格式，它包含网格、PBR 材质、灯光和相机。在 Blender 中可通过 File > Import > glTF 导入。导出的 GLB 默认不含 UV（Bob 是在世界空间中通过盒状投影贴图的）；如果目标引擎需要 UV，可运行 `python3 tools/glb_uv.py in.g
