# 6.3 古画立体浏览 · 单张山水画的分层深度视差

> 《图像处理》大作业 6.3：将山水画局部转为立体场景，小幅移动视角观察视差与遮挡，对照原画和深度图。

本仓库实现离线资产烘焙管线：**Depth Anything V2 深度估计 → 墨色深度先验 + 留白/云雾/水面先验 + 边缘引导融合（手动算法）→ 墨色区域分层 → 触地点定序 → 三层剪纸立牌与侧视展示图**。
所有深度、分层、渲染产物都在 `outputs/` 下；前端 Three.js 交互（`web/`）为预留目录，尚未实现。

## 效果预览

| 溪山行旅图（局部）· 三层侧视 | 沈周《亭柳图》· 三层侧视 |
|---|---|
| ![xishan sideview](outputs/xishan_large/layers3/sideview.jpg) | ![shenzhou sideview](outputs/shenzhou_large/layers3/sideview.jpg) |

| 溪山行旅图（局部）· 三层展台 | 沈周《亭柳图》· 三层展台 |
|---|---|
| ![xishan render](outputs/xishan_large/layers3/render.jpg) | ![shenzhou render](outputs/shenzhou_large/layers3/render.jpg) |

更多对比图：
- `outputs/xishan_large/compare.jpg`：原画 / DAV2-L / 优化 + 定序 / 区域分层 四联对比
- `outputs/xishan_large/compare_small_vs_large.jpg`：原画 / DAV2-S / DAV2-L / fused S / fused L 五联对比
- `outputs/xishan_large/layers3/look_left.jpg`、`look_right.jpg`：视差两端（近/中/远 24/10/3 px）

> 注：`outputs/`、`models/`、`tmp/` 被 `.gitignore` 忽略，随项目文件夹一并交付。

## 目录结构

```
.
├── assets/raw/                    # 原始画作素材（输入）
├── pipeline/                      # 主链路（Python 包，python -m pipeline.<模块>）
│   ├── __init__.py                #   包说明 / 版本
│   ├── common.py                  #   公共工具（归一化 / 滤波 / 可视化 / 读取）
│   ├── run_pipeline.py            #   主入口：深度 → 优化 → 分层 → 定序 → scene 资产
│   ├── depth_infer.py             #   深度推理（Depth Anything V2）
│   ├── depth_optimize.py          #   深度优化（墨色先验 + 留白先验 + 融合 + 法线）
│   ├── ink_prior.py               #   第一版墨色先验（消融对照）
│   ├── ink_layers.py              #   SLIC 墨色区域分层
│   ├── object_masks.py            #   可选：SlimSAM 自动掩码 → 景物整体分区（无类别标签）
│   ├── layer_order.py             #   触地点定序
│   ├── build_three_layers.py      #   三层剪纸素材（近/中/远 RGBA + 视差自检）
│   ├── render_stage.py            #   三层展台效果图
│   └── render_sideview.py         #   三层侧视立牌图
├── experiments/                   # 探索实验脚本（弃用路线，不参与主链路）
│   ├── depth_marigold.py          #   Marigold 扩散深度（实测有横向条纹伪影）
│   ├── depth_moge.py              #   MoGe-2 点图深度（实测高频亮斑、景物错位）
│   └── depth_fuse.py              #   多深度源融合（实测负收益）
├── tests/
│   └── test_pipeline.py           # 单元测试（合成图、CPU、无需权重）
├── outputs/                       # 全部运行产物（gitignored）
│   ├── xishan_large/              # 溪山行旅图 · DAV2-Large（最终成品）
│   ├── shenzhou_large/            # 亭柳图 · DAV2-Large（最终成品）
│   ├── xishan_small/              # 溪山行旅图 · DAV2-Small（对照）
│   ├── shenzhou_small/            # 亭柳图 · DAV2-Small（对照）
│   └── experiments/               # 探索阶段产物（消融 / 对照组 / 弃用路线 / 旧版 v1 场景）
├── models/                        # 模型权重（gitignored）
│   ├── Depth-Anything-V2-Large-hf/
│   ├── Depth-Anything-V2-Small-hf/
│   └── SlimSAM-uniform-77/        #   可选：object_masks.py 用（39 MB）
├── web/                           # 前端占位（Three.js，未实现）
├── scripts/                       # 预留
├── tmp/                           # 本地环境（gitignored）
├── pyproject.toml                 # 包元数据与依赖声明
├── requirements.txt
├── 项目规划_6.3_古画立体浏览.md
└── 单图深度渲染研究调研_6.3.md
```

### 原始素材（assets/raw/）

| 文件 | 内容 | 用途 |
|---|---|---|
| `xishan_crop_trees_2048.jpg` | 北宋·范宽《溪山行旅图》局部（树 / 前景岩石），2048×2048 | 主素材 → `xishan_large`、`xishan_small` |
| `shenzhou_pavilion.jpg` | 明·沈周《亭柳图》，3840×2531 | 主素材 → `shenzhou_large`、`shenzhou_small` |
| `xishan_xinglv_2809x5633.jpg` | 《溪山行旅图》全图，2809×5633 | 备用 |
| `liu_songnian_scroll_6000.png` | 刘松年长卷条幅，3840×363 | 备用 |

## 管线总览

```
assets/raw/xxx.jpg
   │
   ├─[1] depth_infer.py      Depth Anything V2（Small / Large，@1036）──→ d_model（相对逆深度，亮=近）
   │
   ├─[2] depth_optimize.py   手动算法① InkPrior v2：明度 / 饱和度 / 笔触密度 / 纵向位置
   │                         手动算法② VoidPrior：留白·云雾·水面 + 自适应融合 + 引导滤波 + 法线图
   │
   ├─[3] ink_layers.py       手动算法③ SLIC 超像素 + Lab 颜色合并 → 区域标签（≤12 块）
   │
   ├─[4] layer_order.py      手动算法④ 触地点定序（contact，β=0.6）+ 组内残差保留 → 定序深度
   │
   └─ scene 资产：original.jpg / depth16.png / depth_model16.png / normal.png / labels.png / contacts.jpg / scene.json
          │
          ├─ build_three_layers.py   区域 → 近/中/远三层 RGBA 剪纸卡 + Telea 窄环补洞 + 视差/展台自检
          ├─ render_stage.py         三层展台效果图 render.jpg
          └─ render_sideview.py      三层侧视立牌图 sideview.jpg（模切白边异形立牌 + 错落透视 + 投影 + 宋体标签）
```

`[1]–[4]` 由 `run_pipeline.py` 一条命令串联。

## 模块说明

`pipeline/` 是一个标准 Python 包：既可 `from pipeline import depth_optimize` 那样当库调用，也可 `python -m pipeline.<模块>` 单独运行（`--help` 查看参数）；`experiments/` 下的探索脚本同样以 `python -m experiments.<模块>` 运行。

| 脚本 | 阶段 | 说明 |
|---|---|---|
| `pipeline/common.py` | 公共工具 | `percentile_norm / box_filter / guided_filter / colorize / label / read_image / load_depth16`，主链路与 experiments 共用 |
| `pipeline/run_pipeline.py` | 主入口 | 一条命令串联 深度→优化→分层→定序→导出；`--depth` 复用已有 16-bit 深度跳过推理，`--masks` 复用已有掩码 |
| `pipeline/depth_infer.py` | 深度 | 用 transformers 加载本地 DAV2，输出 16-bit 相对逆深度 PNG（亮=近）；`--tta` 可选 4 翻转 × 2 尺度 |
| `pipeline/depth_optimize.py` | 深度优化 | InkPrior v2（明度 0.40 / 饱和度 0.10·色度门控 / 笔触密度 0.30 / 纵向位置 0.20·三远幂次）+ VoidPrior（留白·云雾→最远，水面→中远）+ 自适应融合 `w_model = α + (1−α)·conf`（留白/云雾处压低模型可信度）+ 引导滤波（r=16, eps=1e-2）+ 法线图（OpenGL，+Y 向上）；`--ablate` 输出 α 消融图 |
| `pipeline/ink_prior.py` | v1 先验 | 第一版三项墨色先验（明度 / 笔触密度 / 纵向位置）+ 边缘引导融合，保留作消融对照 |
| `pipeline/ink_layers.py` | 区域分层 | SLIC 超像素 → 邻接图按 Lab 颜色合并 → 小区域并入相邻大区域；依赖 `cv2.ximgproc`（opencv-contrib） |
| `pipeline/object_masks.py` | 景物整体 | 可选层：SlimSAM 自动掩码（transformers `SamModel` + `pipeline("mask-generation")`，无需类别标签）→ 按面积从大到小贪心分区；`apply_object_constraints` 把同一对象覆盖的区域号约束到同组（供 `build_three_layers --objects` 调用） |
| `pipeline/layer_order.py` | 定序 | 触地点（层内 98% 分位行）处深度中位数 + β 构图证据，使层等级单调；`meany` 旧判据保留作 A/B；无掩码时退化为 k-means 深度分层 |
| `pipeline/build_three_layers.py` | 三层素材 | 区域按画人工分组为 近/中/远；远层铺满画布，仅对位移后会露出的窄环带做 Telea 补洞；导出 near/mid/far.png、layers3.json、aligned / stage / look_left / look_right / preview |
| `pipeline/render_stage.py` | 展台图 | 远/中/近三张剪纸卡并排 + 标题/图注；`--ignore-ids` 剔除误入分组的区域（如亭柳图 id1 画布边框） |
| `pipeline/render_sideview.py` | 侧视图 | 对照参考图的立牌风：左上白边细框「原画 / 深度图」小图（角上宋体角标）+ 三张异形剪纸立牌——`diecut_margin` 沿轮廓裁切并留宣纸白边（圆角化模切外形），**下半部分（`SOLID_LOWER=0.5` 高度内）逐行补齐为实体块**、底边为完整直边，补出的空区用本层画面色彩平滑修补（缩小后 Telea）；自左向右错落后退（`DEPTH_ROW` 逐级抬高基线）、绕竖轴带透视旋转（`YAW` 近 +0.11 / 中 −0.10 / 远 −0.05，基线倾角 `TILT`）、远层雾化；脚下桌面投影 + 接触阴影；宋体两行标签（前景层（近）/ 中景层（中）/ 远景层（远））挂各自基线下方 |
| `experiments/*.py` | 弃用实验 | Marigold / MoGe 推理与多深度源融合脚本。实测均为负收益，不参与主链路，仅保留作报告证据 |

## 环境与依赖

- Python 3.10+（实测 3.13）
- 虚拟环境用 [uv](https://github.com/astral-sh/uv) 管理（实测 uv 0.14.0；本机 `uv.exe` 在 `%LOCALAPPDATA%\Programs\uv`）：
  ```bash
  uv venv --python 3.13 tmp/opt_venv
  uv pip install --python tmp/opt_venv/Scripts/python.exe -r requirements.txt
  ```
  （等价于 `pip install -r requirements.txt`；numpy / opencv-contrib-python-headless / torch / torchvision / transformers / pillow / safetensors；有 NVIDIA GPU 时请装对应 CUDA 版 torch）；依赖同样声明在 `pyproject.toml`，也可 `uv pip install --python tmp/opt_venv/Scripts/python.exe -e .` 安装为可编辑包（包名 `guhua-pipeline`）
- 可选 mmseg 环境（仅跑 MMSeg 系模型如 ShanShuiSeg-B5 时需要，与主环境隔离）：`tmp/mmseg_venv`，uv 创建的 Python 3.8.20，含 torch 1.12.1+cpu、torchvision 0.13.1+cpu、mmcv-full 1.6.2（OpenMMLab 预编译 CPU wheel）、mmsegmentation 0.30.0、numpy 1.24.4、Pillow 10.4.0、opencv-python-headless 4.10、setuptools 74
- 模型权重放到 `models/`（每个目录含 `config.json`、`preprocessor_config.json`、`model.safetensors`）：

| 目录 | 说明 | safetensors 大小 |
|---|---|---|
| `models/Depth-Anything-V2-Large-hf/` | 主用（最终成品） | 1.34 GB |
| `models/Depth-Anything-V2-Small-hf/` | 对照 | 99 MB |
| `models/SlimSAM-uniform-77/` | 可选：`object_masks.py` 景物整体掩码 | 39 MB |
| `models/sam-vit-base/` | 可选：更大的 SAM（`object_masks.py --model` 用） | 375 MB |

下载来源（任选其一，权重相同）：
- ModelScope（更快）：`https://www.modelscope.cn/models/depth-anything/Depth-Anything-V2-Large-hf`
- HuggingFace：`https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf`（国内可用 `https://hf-mirror.com/depth-anything/Depth-Anything-V2-Large-hf`）
- Large 权重 SHA256：`4e01e34ed5549b529b70b92d53226bc370f03041977b390d3dde45d47f516cf9`
- SlimSAM-uniform-77：`https://www.modelscope.cn/models/Zigeng/SlimSAM-uniform-77`（`resolve/master/<file>` 取 `config.json`、`preprocessor_config.json`、`model.safetensors`）
- SAM ViT-B：`https://www.modelscope.cn/models/facebook/sam-vit-base`（文件同上；`sam-vit-large` / `sam-vit-huge` 也在 ModelScope 有镜像，CPU 上更慢）

## 开发与测试

```bash
python -m unittest discover -s tests -v     # 11 项基础单测（合成图、CPU、无需权重，约 0.2 s）
python -m pipeline.run_pipeline --help      # 任意模块的参数说明（其余模块同理）
python -m experiments.depth_fuse --help     # 探索脚本同样以模块方式运行
```

## 快速开始

以下命令均在仓库根目录执行；无 GPU 时自动使用 CPU。

**溪山行旅图（Large，最终成品）**

```bash
# 1) 深度 → 优化 → 区域分层 → 触地点定序 → scene 资产（输出到 outputs/xishan_large）
python -m pipeline.run_pipeline assets/raw/xishan_crop_trees_2048.jpg \
    --model models/Depth-Anything-V2-Large-hf --size 1036 \
    --out outputs/xishan_large

# 2) 三层剪纸素材（溪山分组：近 8,9,10,11,12 / 中 2,6,7 / 远 1,3,4,5）
python -m pipeline.build_three_layers \
    --image outputs/xishan_large/original.jpg \
    --labels outputs/xishan_large/labels.png \
    --out outputs/xishan_large/layers3

# 3) 三层展台图 / 三层侧视图
python -m pipeline.render_stage \
    --src outputs/xishan_large/layers3 --labels outputs/xishan_large/labels.png \
    --out outputs/xishan_large/layers3/render.jpg
python -m pipeline.render_sideview \
    --src outputs/xishan_large/layers3 --labels outputs/xishan_large/labels.png \
    --out outputs/xishan_large/layers3/sideview.jpg
```

**沈周《亭柳图》（Large，最终成品；分组不同，区域 1 为误入分组的画布边框，渲染时用 `--ignore-ids 1` 剔除）**

```bash
python -m pipeline.run_pipeline assets/raw/shenzhou_pavilion.jpg \
    --model models/Depth-Anything-V2-Large-hf --size 1036 \
    --out outputs/shenzhou_large
python -m pipeline.build_three_layers \
    --image outputs/shenzhou_large/original.jpg --labels outputs/shenzhou_large/labels.png \
    --near 7,9,11,13 --mid 1,8,10,12 --far 2,3,4,5,6 \
    --out outputs/shenzhou_large/layers3
python -m pipeline.render_stage \
    --src outputs/shenzhou_large/layers3 --labels outputs/shenzhou_large/labels.png \
    --out outputs/shenzhou_large/layers3/render.jpg --ignore-ids 1 \
    --title "沈周《亭柳图》· 三层剪纸" --captions "远山 · 天空,湖面 · 水亭,垂柳 · 前景岩石"
python -m pipeline.render_sideview \
    --src outputs/shenzhou_large/layers3 --labels outputs/shenzhou_large/labels.png \
    --ignore-ids 1 --out outputs/shenzhou_large/layers3/sideview.jpg
```

**Small 对照**：把 `--model` 换成 `models/Depth-Anything-V2-Small-hf`（分组同上），输出目录改为 `outputs/*_small`；也可用 `--depth <已有 depth_model16.png>` 复用已有深度跳过推理。

**景物整体掩码（可选，`object_masks.py`：类别无关，不分类别标签）**：SlimSAM 自动掩码 → 按面积从大到小贪心放置（嵌套局部掩码让位给整体掩码）→ `objects.png` 对象分区图；传给 `build_three_layers.py --objects` 后，同一对象覆盖的多个区域号会自动并入同一组（某对象占 ≥60% 的区域号为主体内，其余 ≥15% 占比且面积 ≤3× 对象面积的区域号随之入组；无明确主体的掩码只报告不动）。查士标示例（垂柳树冠+树干被识别为一个整体，自动把 id5 从 mid 移入 near）：

```bash
python -m pipeline.object_masks outputs/zhashibiao_large/original.jpg \
    --model models/SlimSAM-uniform-77 --out outputs/zhashibiao_large/objects
python -m pipeline.build_three_layers \
    --image outputs/zhashibiao_large/original.jpg --labels outputs/zhashibiao_large/labels.png \
    --near 2,6,7,9,10,11,12 --mid 4,5,8 --far 1,3 \
    --objects outputs/zhashibiao_large/objects/objects.png --out outputs/zhashibiao_large/layers3
```

CPU 耗时：`--points-per-crop 32` 约 6 min/幅（SlimSAM：47 个掩码→16 对象，未覆盖 60.4%；SAM ViT-B `--model models/sam-vit-base`：401.8 s，65 个掩码→20 个实例，未覆盖 62.4%）；`--points-per-crop 16` 约 40 s 但掩码更少。产物 `objects/{objects.png, objects_overlay.jpg, objects_vis.jpg（独立分割实例图）, objects.json}`。注意：SAM ViT-B 的实例图（`outputs/zhashibiao_large/objects_sam_b/`）里个别掩码会把相邻淡色带与对岸树混成一条（如对象7：id3 31% + id5 64%），直接喂 `--objects` 会误把 id3 并入 near，故约束仍用 SlimSAM 版结果、ViT-B 版作实例图展示。

### 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--size` | 1036 | 推理长边（518 或 1036；1036 明显更好） |
| `--alpha` | 0.35 | 融合时对模型深度的信任下限（0.15–0.35 观感最好） |
| `--framing` | gaoyuan | 三远构图纵向先验幂次：gaoyuan / shenyuan / pingyuan |
| `--void-strength` | 0.85 | 留白/云雾/水面压向远景的力度 |
| `--beta` | 0.6 | 触地点定序中构图证据的权重 |
| `--max-shift` | 80 | 前端相机平移上限（px，写入 scene.json） |
| `--ignore-ids` | — | 显示时剔除的区域号（`render_stage.py` / `render_sideview.py`） |
| `--top-crop` | — | 按层裁掉顶部细条，格式 `层名:比例`（`render_sideview.py`） |
| `--objects` | — | `build_three_layers.py`：`object_masks.py` 产出的 `objects.png`，同一对象覆盖的区域号自动约束到同组（`--obj-min-share 0.15` / `--obj-majority 0.60` / `--obj-max-ratio 3.0`） |
| `YAW` / `TILT` | near +0.11 +0.050 / mid −0.10 −0.025 / far −0.05 −0.020 | `render_sideview.py` 顶部常量：绕竖轴透视旋转量（正值 = 右近右高）与基线倾角 |
| `MARGIN` | near/mid 20、far 18 | `render_sideview.py`：立牌模切白边宽度（工作分辨率 px） |
| `SOLID_LOWER` | 0.5 | `render_sideview.py`：立牌自下而上补齐为实体块（下半部分保持完整）的高度比例 |

## 产物说明（outputs/）

### 最终 scene 目录（`xishan_large/`、`shenzhou_large/`、`xishan_small/`、`shenzhou_small/`）

| 文件 | 含义 |
|---|---|
| `original.jpg` | 原画（pipeline 内重编码，前端底图） |
| `depth_model16.png` | 模型原始 16-bit 深度（亮=近，未融合） |
| `depth16.png` | 优化 + 定序后的 16-bit 深度（亮=近） |
| `normal.png` | 定序深度的法线贴图（OpenGL 约定 +Y 向上，BGR） |
| `labels.png` | 区域标签（0 = 未覆盖，1..N = SLIC 区域号） |
| `contacts.jpg` | 触地点定序标注（调试 / 报告用） |
| `scene.json` | 尺寸、深度推理（模型 / 分辨率 / 设备）、优化参数、各层 level / contact_y / area、`max_shift_px` |
| `compare.jpg` | 四联对比：原画 / DAV2 / 优化定序 / 区域（`xishan_large`、`xishan_small`、`shenzhou_large` 有） |
| `compare_small_vs_large.jpg` | 五联对比：原画 / DAV2-S / DAV2-L / fused S / fused L（仅 `*_large` 有） |
| `layers3/near.png` `mid.png` `far.png` | 三层 RGBA 剪纸（远层为补洞后的满幅背景） |
| `layers3/layers3.json` | 三层分组、视差位移 px、覆盖率、补洞占比 |
| `layers3/aligned.jpg` `stage.jpg` `look_left.jpg` `look_right.jpg` `preview.jpg` | 三层对齐还原、展台、视差两端与四联预览 |
| `layers3/render.jpg` | 三层展台效果图（`render_stage.py`） |
| `layers3/sideview.jpg` | 三层侧视立牌图（`render_sideview.py`） |
| `layers3/sideview_schematic.jpg` | 早期斜视爆炸示意图（仅 `xishan_small` 保留） |

> 注：`shenzhou_small/` 仅包含 scene 资产（未再构建 `layers3/`）；`compare_small_vs_large.jpg` 只有两个 `*_large` 目录有。

### 探索实验产物（`outputs/experiments/`）

| 目录 | 内容 |
|---|---|
| `dav2_test/`、`dav2_test_1036/`、`dav2_tta_1036/` | DAV2-Small 的分辨率（518 vs 1036）与 TTA 对比 |
| `dav2_large_1036/`、`dav2_large_518/` | DAV2-Large 深度（含 `compare_small_vs_large.jpg`） |
| `ink_prior_test/`、`ink_prior_a015/`、`ink_prior_a060/`、`ink_fuse_tta/` | 第一版墨色先验与 α 消融 |
| `ink_layers/` | SLIC 区域分割中间产物 |
| `layer_order_contact/`、`layer_order_kmeans/`、`layer_order_meany/` 等 | 触地点定序与 k-means / meany 等判据对照 |
| `depth_opt_xishan/` | 新版深度优化独立演示（含 `ablation.jpg`、`optimize_compare.jpg`、法线/void/water 掩码） |
| `marigold_test/`、`moge_test/`、`fused_multi/`、`fused_dav2_marigold/` | 弃用路线（多模型）实验 |
| `xishan_scene/`、`shenzhou_scene/` | 旧版 v1 场景（无 depth_optimize / normal） |

## 实验结果摘要

**Large vs Small（@1036，CPU，同一流程）**

| | 溪山行旅图 | 亭柳图 |
|---|---|---|
| 深度推理耗时 | 56.2 s | 32.7 s |
| 全流程耗时（含优化 / 分层 / 定序） | 64.0 s（Small 15.6 s） | 47.8 s（Small 22.0 s） |
| 模型深度 corr / 平均绝对差 | 0.977 / 0.056 | 0.978 / 0.044 |
| 融合定序后 corr / 平均绝对差 | 0.996 / 0.039 | 0.997 / 0.014 |
| 区域数 / 定序 | 12 层，三层分组不变 | 13 层，定序完全一致 |

- **推理分辨率比换模型更重要**：DAV2-S @1036 明显优于 @518；TTA 肉眼几乎无差异。
- Large 相对 Small 只是略干净（融合后相关 0.996+），主要差异是中层崖面/坡地被推得更远。
- 消融：α = 0.15–0.35 观感最好，α = 0.6 时平涂崖面/天空发脏；Marigold（横向条纹伪影）、MoGe（高频亮斑、景物错位）与多源融合均为负收益。
- 分层与视差：溪山 12 区域分为 近 8–12 / 中 2,6,7 / 远 1,3,4,5；亭柳 13 区域分为 近 7,9,11,13 / 中 1,8,10,12 / 远 2,3,4,5,6。视差上限 近/中/远 = 24/10/3 px；远层仅 Telea 窄环补洞（溪山 6.8% / 亭柳 4.6%）。
- 留白先验：void 掩码 溪山 28.6%（天空/留白）、亭柳 44.5%（湖面/留白）；水面 water 掩码两幅均为 0%（阈值未调，未触发）。
- 法线（溪山）：平均倾角 9.3°，p50 7.2°，p90 21.7°。

## 已知限制与后续

- 三层分组为按画人工指定；`object_masks.py` + `--objects` 已能约束"同一整体不被拆到不同层"（查士标垂柳 id5→near），但 SlimSAM 在写意笔墨上掩码稀疏（未覆盖 ~60%）且偶有跨景物误掩码（如对岸树影+柳梢，触发"无明确主体"只报告），全自动分组仍未实现。
- 只支持小幅视差（大位移会露出未补全区域）；中/近层隐藏带补全与更大视角尚未实现。
- `water` 水面先验未触发（阈值未调）。
- `web/` 前端（Three.js 四模式对照 UI）尚未实现，目前交付为离线资产与展示图。

## 文档与参考

- [项目规划_6.3_古画立体浏览.md](项目规划_6.3_古画立体浏览.md)
- [单图深度渲染研究调研_6.3.md](单图深度渲染研究调研_6.3.md)
- Depth Anything V2：Yang et al., *Depth Anything V2*, NeurIPS 2024, arXiv:2406.09414
- 素材：《溪山行旅图》（北宋·范宽）、《亭柳图》（明·沈周）等公有领域古画高清图
