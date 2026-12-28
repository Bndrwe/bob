<h1>
<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
<img src="docs/logo.svg" alt="Bob" width="230">
</picture>
</h1>

**面向 AI 智能体的 3D 建模、布光和渲染引擎。** 只有一个小文件，无需安装任何依赖。

> **Bob 专为 AI 智能体设计。** 你只需告诉智能体想要什么，它就会写一段简短的 Bob 脚本，
> 根据 Bob 返回的检查结果自行纠错，最后把模型、图片或视频交给你。
> 如果想手动编辑，直接用 Blender 或其他 3D 工具打开 Bob 生成的文件即可。

**[下载最新版本](https://github.com/bndrwe/bob/releases/latest)**，或[用一行命令安装](#如何使用)。
如果你想支持 Bob 的后续开发，欢迎[请我喝杯咖啡](https://buymeacoffee.com/bndrw88)。
有关安装配置和功能的问题，请参阅 [FAQ](docs/FAQ.md)。

- **小巧。** 单个静态二进制文件只有 1,249,792 字节，无需任何依赖。
- **速度快。** 在 Bob 的 31 个部件基准测试中，速度最高可达 Blender 的 654 倍（平均 249 倍）、
  Sculta 0.5.1 的 2.9 倍（平均 1.9 倍），详见[测试数据与局限](#基准测试)。
  长脚本也跑得快，在一块板上连续切削 160 次，构建只需约 0.05 秒。
- **照片级真实感。** CPU 路径追踪器支持 HDRI、物理天空、逼真的金属和玻璃、次表面散射、
  实拍纹理、景深和镜头效果。只需一行 `photo()`，就能把主体置于有窗光的房间里，并配好相机镜头。
- **快速出图。** 告诉智能体“render fast”，Bob 就会直接绘制画面，跳过光线追踪（`--fast`），
  适合打草稿、快速预览和制作长视频。
- **毛发、天气与建筑。** `fur()` 能让任意部件长出毛发、草或绒毛，用 `snow()`、`rain()`、
  `fog()` 和 `wind()` 能营造各种天气，`mat("windows")` 能让你透过整条街的窗户看到亮着灯的房间。
- **角色动画。** 支持骨骼、行走循环和会随动作摆动的头发与绑带，可为游戏引擎导出带命名动画片段的 GLB 文件。
- **专为智能体设计。** 核心语法一屏就能看完（`bob spec`，约 1,200 个 token），其余内容可按名称单独查询（`bob spec gear`）。
  Bob 会为每个部件返回简明的检查结果，包括是否为封闭实体、孔洞数量、体积、尺寸和哪些部件几乎相贴，
  方便智能体自行发现并修复错误。报错信息会给出行号、列号与修复建议。用 `--preview` 无需完整渲染就能检查场景。
  通过 MCP 只需发送一次完整脚本，之后仅发送改动。批处理可在一次调用中构建多个模型或变体。
  以生成同一部件的 20 个变体为例。相比调用 20 次、每次都发送完整脚本的做法，
  一次批量生成时，每个模型的平均 token 用量还不到一半（见 [bench/tokens.py](bench/tokens.py)）。
  可以在命令行中使用 Bob，也可以将它作为 [MCP 服务器](tools/mcp/README.md) 运行。

![Bob 与 Sculta、Blender 的对比](bench/results/figures/summary.png)

## 如何使用

你不用学 Bob，让你的智能体去学就行。

**1. 安装 Bob。** 将下面这段话发给你的编程智能体（Claude Code、Codex、Cursor，或任何能使用命令行的智能体）。

```
Install Bob from github.com/bndrwe/bob by running its installer: tools/install.sh on Linux or
macOS, tools/install.ps1 in PowerShell on Windows. Then run `bob spec` to learn the language.
```

Bob 能在 Linux、云端智能体、Windows 和 macOS 上运行，每个平台都只需一个小程序。
如果你用的是 Claude Desktop、Cursor 或其他 MCP 应用，安装程序还会配置 Bob 的 [MCP 服务器](tools/mcp/README.md)，并打印出需要添加的那行配置。

**2. 用日常语言说出你的需求。**

> A white ceramic coffee mug on a walnut table, soft morning light from a window. Render it at
> 1080p and give me a GLB I can open in Blender.

> A wall bracket for a 25 mm pipe with two screw holes, as an STL I can 3D print.

> A 5 second camera orbit around a brass desk lamp, as a looping GIF.

**3. 让智能体用 Bob 构建模型。** 智能体会写几行 Bob 脚本并运行。Bob 构建每个部件通常只需几毫秒，
还会逐一报告它是否为封闭实体、包含几个独立部分、有几个孔、体积与尺寸是多少，以及有没有两个部件几乎相贴却未连在一起。
最后这项检查能发现人往往要等看到图片才会注意到的问题。

```
warning: parts "mug" and "handle" almost touch (gap 0.0055); join them with add() or move one
- mug: F=98 WT=ok vol=0.167 bbox=[-0.4,-0.4,0]..[0.4,0.4,1]
- handle: F=290 WT=ok vol=0.005 bbox=[0.41,-0.05,0.2]..[0.64,0.05,0.8]
```

智能体读到提示后，把杯柄接到杯身上，再运行一次。

```
- mug: F=400 WT=ok g=1 vol=0.172 bbox=[-0.4,-0.4,0]..[0.62,0.4,1]
```

现在得到了一个带通孔的完整实体（`g=1`，即杯柄围出的孔）。接着 Bob 就会渲染场景。

**4. 拿到文件。** 图片是 PNG，动画是 GIF 或视频，模型可导出为 GLB、STL、OBJ、3MF、STEP 或 USDZ，
供 Blender、3D 打印机、CAD 软件、游戏引擎、iPhone 或网页使用。

**实时预览。** 在 Windows、Linux 和 macOS 上，运行 `bob-live scene.pipe` 可在实时预览窗口中打开场景，每次保存都会自动刷新。
加上 `--lan` 还可以在手机上查看（见[实时预览](tools/live/README.md)）。
`bob-live scene.pipe --page scene.html` 会把当前视图保存为单个文件。你可以把它发给任何人，对方用任意浏览器就能打开，无需安装软件。

**5. 说出想做的改动。** 比如“Make the mug blue and the handle thicker.” 智能体会编辑脚本，Bob 随即重新构建模型，通常远不到一秒就能完成。
如果想手动修改，可以在 Blender 中打开 GLB。Bob 的插件能一并导入材质、相机和灯光（见[在其他工具中使用 Bob 的文件](#在其他工具中使用-bob-的文件)）。

<details>
<summary><b>自行安装</b></summary>

在 Linux 或 macOS 上运行以下命令。

```sh
curl -fsSL https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.sh | sh
```

在 Windows 上，用 PowerShell 运行以下命令。

```powershell
irm https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.ps1 | iex
```

64 位 Linux、Windows（`bob.exe`）和 macOS 各有一个独立的小程序，无需额外依赖。
安装程序会对照发布版的 SHA256SUMS 校验文件。Apple Silicon 上还支持 [Metal](tools/metal/README.md)。
经过形式化证明的是 Linux 版。其他版本用 rustc 编译[同一套源码](tools/native/README.md)，在积累实际使用经验之前仍属实验性质。
每次发布时，GitHub 的机器都会构建并测试这些程序，只有生成的模型与 Linux 版逐字节一致的程序才会随版本发布。
在 Linux 和 Windows 上，不支持 AVX2 的处理器也有符合这一要求的专用版本，安装程序会自动检测处理器。
如果找不到可运行的版本，安装程序会改用 Linux 版，在 Windows 上通过 WSL 运行，在 Mac 上通过 Docker 运行。
安装程序还会把 `skills/bob/SKILL.md` 保存为 Claude Code 技能。使用其他智能体时，请把该文件放到智能体读取指令的位置。

要用显卡渲染，请另外安装 `bob-gpu`。它是与 `bob` 放在同一目录下的独立程序，
通常只需显卡驱动。在 Linux 上使用 AMD 显卡时则需要 ROCm 的 HIP 库。
以下命令适用于 Linux（另见 [Windows 说明](tools/gpu/README.md)）。

```sh
curl -fL --create-dirs -o ~/.local/bin/bob-gpu https://github.com/bndrwe/bob/releases/download/v1.3.3/bob-gpu-linux-x86_64
chmod +x ~/.local/bin/bob-gpu
bob-gpu devices                             # the cards that it can use
bob-gpu render --out house.png house.pipe
```

在 Windows 11 和 WSL 中，NVIDIA RTX 2050、4070 和 4090 笔记本显卡已通过自检。
另有用户报告，Linux 上的 Radeon 880M 和 Windows 11 上的 Radeon RX 6900 XT 也通过了自检。
在更多型号经过测试之前，对 AMD 显卡的支持仍属实验性质。
`bob-gpu check` 可以[测试你的显卡](tools/gpu/README.md#try-your-card)，并将结果写入一个便于发送的文件。

如果需要带骨骼绑定、动画片段和混合形状的 FBX 文件，可以使用另一个独立程序 `bob-fbx`。
以下命令适用于 Linux（另见 [Windows 和 macOS 说明](docs/FBX.md)）。

```sh
curl -fL --create-dirs -o ~/.local/bin/bob-fbx https://github.com/bndrwe/bob/releases/download/v1.3.3/bob-fbx-linux-x86_64
chmod +x ~/.local/bin/bob-fbx
bob-fbx eval --scene --out scene.fbx scene.pipe
```

如需手动下载二进制文件，请前往[最新版本](https://github.com/bndrwe/bob/releases/latest)。
`main` 上每个新生成的二进制文件都会保存在 [`dist/`](dist) 中，并自动发布为新版本。

```sh
curl -LO https://github.com/bndrwe/bob/releases/latest/download/bob-linux-x86_64
curl -LO https://github.com/bndrwe/bob/releases/latest/download/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS && chmod +x bob-linux-x86_64
```

如果程序报 “Illegal instruction” 并停止运行，说明处理器不支持 AVX2，请改用 `bob-linux-x86_64-noavx`。

</details>

<details>
<summary><b>自己编写脚本</b></summary>

`plate.pipe`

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
bob spec        # the language; bob spec gear for one name, bob spec all for every topic
```

`panel = box(1) | inset(top, 0.1, depth=-0.2)` 会让顶面向内凹陷，四周保留 0.1 宽的边框。
每个选中的面都有自己的边框。深度为正时，内侧面会凸起。省略深度时，内侧面与边框齐平。
可以用 `top`、`bottom`、`left`、`right`、`front`、`back` 或 `sides` 按法线方向选面，也可以用 `all` 选中所有面。

更多场景见 [examples/](examples)。

</details>

## 功能特性

- **建模。** 支持长方体、圆柱、圆锥、球体、圆环体、旋转成形、拉伸、管道、地形、渐开线直齿轮和螺纹。
  制作有机形态的部件时，可以沿 3D 路径扫掠、通过多个截面放样、给薄片加厚，也可以使用样条曲线和贝塞尔曲线（用 `resample` 等距采样）。
  还支持弯折、扭转、锥化、曲线和晶格变形，以及实例复制和 3D 文字。
  `join()` 可跳过布尔运算直接合并网格，处理树木和枝叶时速度很快。
  `group("arm/hand", [...], pivot=(x,y,z))` 能为层级结构命名并指定关节原点，让角色的手臂在 Blender 或 three.js 中绕肩部转动。
  用 `load()` 可载入其他工具生成的文件（见[支持的格式](#兼容性)）。
  并集、切除和交集采用精确的局部布尔运算，必要时回退到 BSP。切削大型部件时，如果只涉及几个面，就只会重新计算这些面。
  即使多个切削体相互重叠，`cut([parts])` 或 `cut(part, at=[points])` 也能正确地将它们减去。
  还支持倒角、抽壳、实体化、细分曲面、镜像、阵列和径向复制。
- **几何检查。** Bob 会逐个报告部件的水密性、非流形边和边界边、壳体数量、亏格、体积与包围盒，
  并指出网格破口或孤立碎片的位置，让智能体能自行发现和修复错误。加上 `--full` 还会列出顶点数、三角形数和表面积。
- **材质。** 颜色和 CSS 一样使用 sRGB，例如 `(0.8, 0.1, 0.1)` 或 `"#cc2222"`。
  采用 Principled 风格的 BSDF，支持金属度、粗糙度、玻璃、透明涂层、绒面光泽和自发光。
  可表现符合能量守恒的粗糙金属、实测的金属边缘色调、拉丝金属（直纹、旋纹或放射纹）、
  污渍和指纹造成的不均匀光泽（`rough_var=`），以及瓷器、大理石和蜡的次表面散射。
  水和磨砂玻璃也遵循能量守恒，能让阳光透过并照亮下方的地面，还能呈现波纹。
  支持程序化着色器（木材和地板、大理石、砖墙、噪声、Voronoi 纹理、水波纹、磨损和污垢等）以及 HDR 或 PNG 实拍纹理。
  导入的 OBJ 可沿用自身的 UV 来映射颜色、粗糙度、法线和凹凸贴图，经过切除、合并和姿态调整后，贴图仍能保留到导出的 GLB 中。
  对于没有 UV 的网格，可以用盒状投影贴图（`tools/totex.py` 可转换照片）。
- **草图与平滑融合。** 可用 `rect2d`、`circle2d`、`fillet2d`、`cut2d` 等创建带圆角、孔洞和偏移的平面图形，
  供拉伸或扫掠使用。用 `smooth_add`、`smooth_cut` 和 `smooth_intersect` 能让不同形状平滑过渡（见 [sketch_hinge.pipe](examples/sketch_hinge.pipe)）。
- **脚本内检查。** 如果部件间隙不足，`assert clearance(lid, box) >= 0.2` 会让脚本停止并给出提示。
  还支持 `connected`、`grounded`、`swing_clear` 和 `slide_clear` 等检查，也能检查尺寸、体积和截面。
- **UV。** `unwrap()` 会把部件展开到平面上，方便贴图。导出的 GLB 会保留 UV。
- **毛发与草。** `part | fur(length=, density=, curl=)` 会在渲染时生成一根根毛发，用来表现皮毛、草地、地毯或绒毛。
  它们会随姿态变化，也会在 `wind()` 产生的风中弯曲。默认只导出不带毛发的部件。
  用 `fur(export=true)` 可一并导出约 20,000 根毛发（用 `export=N` 指定其他数量）。
  导出时，毛发会加粗并转成封闭的管状几何体，最多有八种颜色，在 GLB 中占 6 到 7 MB。
  这些毛发是 GLB 网格的一部分，会随骨骼运动。实际打印时，大部分毛发仍然过细。
- **天气。** `snow()`、`rain()` 和 `fog()` 按真实的尺寸和速度模拟雪、雨和雾。雨水会打湿朝上的表面并形成水洼。
  场景中的灯光和阳光会照亮这些天气效果，形成光晕和光束。毛发和天气均由 CPU 渲染。
- **建筑。** `mat("windows")` 能在玻璃后面布置房间和灯具，`grime=` 能让砖墙和混凝土显出陈旧感。
  可以直接复制 [buildings.pipe](examples/buildings.pipe) 中的 `building()` 函数，生成由独立部件组成的整栋房屋。
- **实拍质感。** `photo()` 会布置带窗户的房间、对焦于主体的镜头和胶片色调。
  木纹顺着每个部件的走向延伸，复制品之间有细微差异，边缘略微倒圆（见 [breakfast_photo.pipe](examples/breakfast_photo.pipe)）。
  用 `round=0`、`wear=0` 和 `vary=0` 可关闭这些效果。
- **灯光与渲染。** 支持点光源、聚光灯、圆形或矩形面光源和太阳光，一次调用就能布设成排灯光（`light(at=[...])`），还支持 HDRI 和物理天空。
  路径追踪器采用 BVH 加速结构，配有降噪器，能利用所有 CPU 核心。支持景深、泛光、镜头效果以及 AgX 或 ACES 色调映射。
  用 `--size 1920x1080` 或 `render(size=(3840,2160))` 设置图像尺寸，像素总数上限为 8192x4096。
  `--fast` 或 `render(fast=true)` 让 CPU 直接绘制画面，跳过光线追踪。
  这种模式支持阴影、天空和灯光的反射、玻璃和毛发，不支持运动模糊、镜头模糊、雪和雨。场景中有这些效果时会发出警告。
  `render(transparent=true)` 会输出便于合成的 RGBA PNG，隐藏地面和天空背景，同时保留天空对模型的照明。
  也有 GPU 版本。单独下载的 [bob-gpu](tools/gpu/README.md) 支持 Linux 和 Windows 上的 NVIDIA 和 AMD 显卡。
  对 AMD 显卡的支持仍属实验性质。
  其他实验性版本包括适用于 Apple Silicon 的 [Metal](tools/metal/README.md)，
  以及适用于 Windows 上 NVIDIA 显卡的 [CUDA/OptiX](tools/optix/README.md)。
- **动画。** 场景中的任何元素都可以动起来，支持关键帧、运动路径和运动模糊。
  Bob 可输出 PNG 序列帧、循环 GIF、Y4M 视频或带动画的 GLB 文件（见[下文](#动画)）。
- **角色。** 提供人、鸟和四足动物的骨架，也能自定义骨架。支持姿态控制、脚部贴地锁定、自动蒙皮、
  预设动作（行走、奔跑、待机、跳跃、挥手、振翅）和随动作摆动的头发、耳朵与绑带。
  GLB 会包含蒙皮以及一个或多个命名动画片段（见 `bob spec rig`、[walk_cycle.pipe](examples/walk_cycle.pipe)、[game_character.pipe](examples/game_character.pipe)）。
- **导出。** 可生成包含 PBR 材质、灯光和相机的紧凑 GLB 文件。位置与法线相同的角点共享同一顶点，
  网格规模允许时使用 16 位索引，实拍纹理的路径保存在材质的 extras 字段中。
  还可以导出带骨骼绑定、动画片段和混合形状的二进制 FBX 文件（需单独下载 [`bob-fbx`](docs/FBX.md)），以及 STL 和 OBJ。
  即使场景中只有相机和灯光，也能导出有效的 GLB 文件。

Bob 的语言设计遵循 Sculta-Pipe（Sculta 原名 Forma）。只要 Sculta 脚本用到的操作和选项都在 Bob 的支持范围内，就能原样运行，颜色定义也不例外。
默认启用 `--strict`。与 Sculta 一样，使用 `--no-strict` 时，即使 extrude2d 或 revolve 的轮廓自相交，Bob 也会发出警告并继续构建。

## 动画

场景里的任何元素都可以运动。`render(frames=48, fps=24)` 会逐帧重新执行脚本，并设置时间 `t`（秒）与帧号 `frame`，
所以加上 `| rot(0, 0, 90 * t)` 就能让部件旋转。`--render clip.gif` 会导出循环 GIF，
`clip.y4m` 会导出视频（可用 `ffmpeg -i clip.y4m clip.mp4` 转码），`f.png` 则会输出带编号的序列帧（见 `bob spec anim`）。

## 在其他工具中使用 Bob 的文件

- **Blender、three.js、Unity、Unreal、Godot。** 使用 GLB。它包含网格、PBR 材质、灯光和相机。
  在 Blender 中，选择 File > Import > glTF。用过 `unwrap()` 的部件在 GLB 中带有 UV。
  对其他纹理，Bob 会在世界空间中使用盒状投影。如果目标引擎也需要这些纹理的 UV，
  运行 `python3 tools/glb_uv.py in.glb out.glb` 即可用相同的盒状投影补上。
  `python3 tools/glb_shapes.py` 能根据同一模型的不同版本生成混合形状（变形目标），例如眨眼或微笑（见[操作方法](docs/FAQ.md)）。
  `python3 tools/glb_merge.py in.glb out.glb` 会将使用同一材质的部件合并为一个网格，以减少游戏引擎中的绘制调用次数。每个部件仍会保留自己的命名节点。
  `bob eval --merge --out f.glb f.pipe` 能将任意颜色的部件合并为一个使用单一材质的网格。
  `python3 tools/glb_atlas.py in.glb out.glb` 则借助纹理图集，对带纹理的部件做同样的合并。
- **3D 打印和切片软件。** 使用 3MF 或 STL。`bob eval --scene --out model.3mf part.pipe` 会保留各部件的名称和颜色，
  并以毫米为单位写入文件，因此请设置 `units("mm")`（默认单位为米）。每个部件都必须水密。
  文件不包含打印机设置或打印平台上的排布信息。`bob inspect --json part.stl` 可报告文件中模型的边界、体积和水密性。
- **CAD。** 使用 STEP。每个部件都是一个实体，保留名称、颜色和尺寸。共面的三角形合并为一个面，曲面仍由平面片组成。
- **iPhone、iPad 和 USD 工具。** 使用 USDZ 或 USDA，保留名称和基本材质，单位为米。
- **其他用途。** 可选 OBJ、PLY、OFF、AMF、DAE、X3D 或 WRL。
- **格式转换。** `bob convert part.glb part.step --from mm`。

想用一个简单、可复现的例子检查从 STL 到切片软件的流程，请参阅 [3D 打印交接指南](docs/3d-printing.md)。

`--out` 只保存脚本的最后一个部件，因为前面的部件通常只是中间构建步骤。绑定到骨架上的部件会一起保存。
要保存所有部件，请加上 `--scene`。

```sh
bob eval --scene --out scene.glb scene.pipe
```

一次调用也能生成多个模型。列出多个脚本并指定一个已有的输出目录，加上 `--variant`（或 `--set`）就能改写脚本中的顶层取值，无需编辑脚本。
每次运行都会输出一行 JSON，某次运行失败不会影响后续运行。通过 MCP 调用一次 `eval` 也能传入同样的列表。

```sh
bob eval --out-dir out --variant w=0.8 --variant 'w=1.6;top="steel"' table.pipe chair.pipe
```

在场景 GLB 中，同一次 `inst` 调用生成的副本共享网格和材质。每个副本都保留自己的节点名称和变换。
如果拉伸可能改变折痕角度，或影响非平面四边形拆分为三角形的方式，Bob 会单独烘焙该副本。
对于其他仅位置和材质有别的部件，Bob 只存储一份法线和三角形数据。

木材、大理石、窗户等程序化着色器由 Bob 在内部计算，所以其他工具得到的是基础色。着色器设置保存在材质的 `extras` 字段中。
实拍贴图（`texture=`、`rough_tex=`、`bump_tex=`）也会按脚本给出的路径保存在这里。
Blender 插件 `tools/blender/bob_import.py` 能把这些着色器和实拍贴图重建为可编辑的节点材质，
包括通过 `def oak(m) = mat(m, ...)` 这类辅助函数设置的材质。它还可以把材质烘焙为图像贴图，并设置 Bob 的相机、灯光、天空和地面。
先通过 Edit > Preferences > Add-ons > Install 安装插件，再通过 File > Import > Bob scene 导入用 `--scene` 导出的 GLB 或 `.pipe` 文件。
你也可以[在后台保存打包好的 `.blend` 文件](tools/blender/README.md#save-an-editable-file)，并将各部件的原点设在中心或底部。

## 基准测试

在一台共享的 4 核机器上，对 `bench/tasks` 中的 32 个测试部件各运行 5 次。
各项数据取 31 个部件的几何平均值。计算平均值时排除了国际象棋的兵，因为 Blender 的对应脚本没用布尔运算，所做的工作不同。
每个引擎都要启动、构建部件并保存 GLB。

| | Bob | Sculta 0.5.1 | Blender 4.0.2 |
|---|---|---|---|
| 全程耗时（启动、构建、保存 GLB） | 2.46 ms | 4.73 ms（Bob 的 1.9 倍） | 613 ms（Bob 的 249 倍） |
| 仅建模耗时 | 1.00 ms | 1.89 ms（Bob 的 1.9 倍） | 31.5 ms（Bob 的 32 倍） |
| 峰值内存 | 1.72 MB | 7.99 MB（Bob 的 4.7 倍） | 220 MB（Bob 的 128 倍） |
| 冷启动 | 0.95 ms | 2.05 ms | 411 ms |
| 程序大小 | 1.25 MB | 7.28 MB | 149 MB，另有 466 MB 的库文件 |
| 脚本长度（单词和符号数） | 70 | 70（同一份脚本） | 719（含必需的 bpy 辅助函数） |
| 封闭实体 | 32 / 32 | 32 / 32 | 32 / 32 |

在全部 31 个部件上，Bob 都比 Sculta 快，速度为后者的 1.3 至 2.9 倍。
按全程耗时比较，Bob 在每个部件上也都比 Blender 快，速度为后者的 57 至 654 倍。
由于使用共享机器，单个部件的速度比会有一定波动。这些是 Bob 自己的测试部件，体量小、构建快，因此 Blender 的耗时主要花在启动上。

以下在 Bob 和 Sculta 0.5.1 上原样运行相同脚本，统计从启动到保存 GLB 的耗时，取几何平均值。

| | 速度比（Bob / Sculta） | Bob 更快的用例数 |
|---|---|---|
| Sculta 自己的切削测试 | 2.2 倍 | 8 / 8 |
| Sculta 的 100 个较大模型，每个最多 30 个部件 | 1.9 倍 | 98 / 100 |
| 规模递增的脚本（切削、合并、球体、循环） | 2.1 倍 | 17 / 18 |

给含 400 个点的轮廓倒角约需 0.01 秒。在一块板上开四个 64 边形孔并应用 `bevel(all)`，构建约需 0.03 秒，孔沿保持精确。
在一个 384x192 的球体上切出 268 个陨石坑约需 1.1 秒。
完整测试方法和各部件的数据表见 [bench/results/BLENDER.md](bench/results/BLENDER.md)。
图表见 [bench/results/figures/benchmarks.pdf](bench/results/figures/benchmarks.pdf)。

要自行测试，可用 `python3 bench/compare.py` 逐个部件与 Sculta 对比并计时，
用 `python3 bench/blender_bench.py` 加入 Blender 对比，用 `bench/tests.sh` 运行回归测试套件。
所需环境见 [bench/README.md](bench/README.md)。

## 兼容性

- **运行环境。** 支持 64 位 Linux、Windows 10 及以上版本和 macOS 13 及以上版本，适用于所有 64 位 Intel 和 AMD 处理器以及 Apple Silicon。
  对于不支持 AVX2 的处理器（2013 年以前的大多数型号，以及此后很长一段时间内的低价型号），Linux 和 Windows 有专用版本，速度较慢，也未经形式化证明。
  Windows 和 macOS 版本在 GitHub 的机器上构建和测试，在积累实际使用经验之前仍属实验性质（见[详细说明](tools/native/README.md)）。
- **渲染设备。** 可以使用 CPU 的所有核心，也可单独下载 [`bob-gpu`](tools/gpu/README.md) 用显卡渲染。
  支持 Linux 和 Windows 上的 NVIDIA 显卡，对 AMD 显卡的支持仍属实验性质。
  另有两个实验性版本，分别为 [Apple Silicon 上的 Metal](tools/metal/README.md) 和 [Windows 上使用 NVIDIA 显卡的 CUDA/OptiX](tools/optix/README.md)。
- **导入。** 用 `load("file.glb")` 可导入 GLB、glTF、STL、OBJ、3MF、PLY 和 OFF。
  如果文件以 Y 轴为上方却未标明，可用 `yup=true` 旋转模型。只导入形状和基本材质，不导入纹理或动画。
- **导出。** 支持 GLB、STL、OBJ、3MF、STEP、USDZ、USDA、PLY、OFF、AMF、DAE、X3D 和 WRL。
  `--draw f.svg` 可绘制正视图、右视图和俯视图，并标出隐藏线和整体尺寸。
- **Sculta 脚本。** 只要用到的操作和选项都在 Bob 的支持范围内，脚本就能原样运行。遇到未知选项会直接报错并指出选项名，不会悄悄改变行为。
- **材质。** 每个部件只能有一种材质。`a | add(b)` 会保留 `a` 的材质并发出警告。要保留不同颜色，请把各部分作为独立部件。

## 构建

Bob 使用 Anthropic 开发的、经过形式化验证的系统编程语言 [Rattle](https://github.com/anthropics/rattle) 编写。
所有源文件的扩展名都是 `.rt`。

- `src/*.rt` 包含建模器、布尔运算、导出器和路径追踪器。只有 `cli.rt` 执行 I/O，其他模块都受隔离限制。
  `bazel build //:bob_proved` 会证明所有运算符、索引访问、类型转换和浮点运算都是安全的。
  如果边界取决于输入，`src/at.rt` 和 `src/conv.rt` 会在运行时检查，越界时像 Rust 一样触发 panic。
- `kernel/` 中的 Rattle 代码为封闭实体检查和 GLB 容器提供了经过证明的契约。详见 [kernel/README.md](kernel/README.md)。
- `heap/` 包含 Rattle 库中内存分配器的精简版及其形式化证明。详见 [heap/README.md](heap/README.md)。

```sh
ln -s /path/to/rattle third_party/rattle   # a checkout of anthropics/rattle, with build/rattle bootstrapped
bazel build //:bob                         # optimized, proofs skipped
bazel build //:bob_with_symbols            # with function names, for profilers
bazel build //:bob_proved                  # proves the kernel's contracts and the whole program safe
```

## 许可

采用 MIT 许可证。详见 [LICENSE](LICENSE)。
