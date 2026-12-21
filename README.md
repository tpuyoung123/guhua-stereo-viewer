# 古画立体浏览 · 单张山水画的三层深度分层管线

> 《图像处理》大作业 6.3：将中国山水画转换为三层景深立牌与可交互视差场景。  
> 动画与艺术效果图见本地 `outputs/`（生成产物不纳入版本管理）。

## 管线总览

```text
输入山水画
 ├─[1] 复合深度与语义（src/depth/engine.py）
 │     Marigold Depth v1.1 + CLPD SegFormer-B5 (15 类)
 │     + DA3 掩码多尺度（默认 Small，可切 Base/Large）+ 绘画先验 + CUDA 联合双边边缘吸附
 ├─[2] 深度增强（src/depth/fusion.py）
 │     Dc = percentile_norm(0.9·Dref_q + 0.1·Ink/Void 先验)
 │     depth_raw = DAV2-Small 原始深度（可切换 Large）
 ├─[3] 三层分层（src/layering/labels.py）
 │     FH 单元 + 残差就近归并 + 迭代跨高度合并
 │     → α-expansion 图割 + 退化双峰保护/边缘加权图割
 │     → CLPD 整树多数投票 + 根带-地面锚定 + 树冠内孔填充
 │     → 强制封闭孔融合 → 最小分块 0.1%
 │     → 全分辨率引导滤波边缘细化
 │     → 门限化低纹理约束（仅顶部连通天空/云雾归远；小面积高纯度水体一致性投票）
 └─[4] 场景烘焙（src/workflow/runner.py + src/layering/ldi.py + src/completion/generative.py + src/completion/superres.py）
       LDI 建层（Type-1 重叠 / Type-2 隐藏带）→ LaMa / 可选 SDXL-Inpainting → UHD → manifest
```

## 仓库结构

```text
.
├── src/                            # 统一 Python 包（按流程阶段分类）
│   ├── core/                       #   config / common / frame_utils
│   ├── depth/                      #   engine / fusion / estimator / infer / prior / optimize
│   │   └── methods/                #   marigold / da3 / semantic / common
│   ├── layering/                   #   labels / ldi / regions / order / grouping / masks / three_layers
│   ├── completion/                 #   inpaint / generative / superres
│   ├── rendering/                  #   alpha / sideview / stage
│   ├── export/                     #   web manifest & assets
│   └── workflow/                   #   runner / scene / pipeline（生产处理入口）
├── tests/                          # 本地单元测试与测试脚本（不纳入版本管理）
├── web/                            # Vite + Three.js 纯静态前端
├── configs/defaults.json           # 默认参数与环境变量快照
├── .github/workflows/ci.yml
├── .gitignore / README.md / pyproject.toml / requirements.txt
└── experiments/                    # 本地实验脚本/数据/参考库/文档（gitignored）
```

> 根目录独立文件仅保留 `.gitignore`、`README.md`、`pyproject.toml`、`requirements.txt`；实验脚本、数据、参考库与设计文档统一放在本地 `experiments/`，本地测试保留在 `tests/`，它们与生成产物 `outputs/`、模型权重 `models/` 一样不纳入版本管理。

## 快速开始

### 1. 安装

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev,scene]"
```

完整场景流程还需 `stage1` 权重依赖，见 `requirements.txt` 注释；`simple-lama-inpainting` 与 `depth-anything-3` 建议 `--no-deps` 安装以避免覆盖 torch/numpy。

### 2. 模型权重放置

默认从仓库根目录 `models/` 读取（可拖 `--models-dir` 指定其他目录）：

| 模型 | 路径 | 用途 |
|---|---|---|
| Depth Anything V2 Small / Large | `models/Depth-Anything-V2-Small-hf/`、`models/Depth-Anything-V2-Large-hf/` | 深度增强辅助 raw（默认 Small） |
| Marigold Depth v1.1 | `models/marigold-depth-v1-1/` | Stage 1 全局深度 |
| CLPD SegFormer-B5 | `models/clpd-segformer-b5/` | 15 类山水语义 |
| DA3 深度模型 | `models/da3-small/`（默认）、`models/da3-base/`、`models/da3mono-large/` | Stage 1 掩码多尺度细节深度（`--da3-model` 或 `DA3_MODEL` 切换） |
| big-lama | `models/big-lama.pt` | 隐藏带遮挡补全（`--no-sd` 时仍需） |
| SDXL-Inpainting（可选） | `models/sdxl-inpaint/` | 隐藏带生成式补全（默认磁盘 mmap 卸载 TextEncoder，offload 缓存约 1.9GB） |
| SlimSAM-uniform-77（可选） | `models/SlimSAM-uniform-77/` | 本地对象掩码工具 |

### 3. 运行

```bash
# 单图 → 完整场景资产（LDI / 补全 / UHD / manifest）
python -m src.workflow.scene \
    --image path/to/painting.jpg \
    --scene-id demo --out-root outputs/scenes --models-dir models --no-sd

# 本地基础管线
python -m src.workflow.pipeline path/to/painting.jpg --out outputs/xishan_large
```

### 4. 前端

Vite + Three.js 纯静态前端，直接读取 `outputs/scenes`：

```bash
cd web
npm install
npm run dev          # http://localhost:5173，自动托管 ../outputs/scenes
npm run build        # 产物在 web/dist/
npm run preview      # http://localhost:4173，自动托管 ../outputs/scenes
```

- 场景索引为 `/assets/scenes/index.json`：场景管线结束时会自动更新 `outputs/scenes/index.json`，开发/预览服务器也会实时生成。
- 前端仅读取 `/assets/scenes/index.json`、`/assets/scenes/<scene_id>/manifest.json` 及场景静态资产，不依赖后端 API。
- 支持 `?scene=<scene_id>` 直接打开指定场景；独立静态部署时将 `outputs/scenes` 映射或复制到站点 `/assets/scenes` 即可。

环境变量（默认值见 `configs/defaults.json`）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `DEPTH_MODE` | `D` | `D`=0.9 参考深度+0.1 Ink/Void；`B`=原始参考深度 |
| `DEPTH_USE_PRIOR` | `1` | 是否启用 Ink/Void 0.1 融合 |
| `DEPTH_USE_AUX` | `1` | 是否用 DAV2 原始深度作为辅助 `depth_raw` |
| `DEPTH_AUX_MODEL` | `Depth-Anything-V2-Small-hf` | 可切换 `Depth-Anything-V2-Large-hf` |
| `DEPTH_AUX_MODEL_DIR` | — | 显式指定 DAV2 权重目录 |
| `DEPTH_PRIOR_WEIGHT` | `0.1` | Ink/Void 融合权重 |
| `DA3_MODEL` | `da3-small` | DA3 权重目录名：`da3-small` / `da3-base` / `da3mono-large` |
| `MARIGOLD_STEPS` | `3` | Marigold 去噪步数（原 4） |
| `MARIGOLD_ENSEMBLE` | `2` | Marigold 集成数（原 4） |
| `MARIGOLD_RESOLUTION` | `768` | Marigold 处理分辨率（降至 640/704 会损失细节，不建议） |
| `MARIGOLD_ATTENTION_SLICING` | `0` | 设为 `1` 启用省显存 attention slicing（更慢） |
| `MARIGOLD_CHANNELS_LAST` | `1` | UNet/VAE channels_last 布局 |
| `MARIGOLD_BATCH_DECODE` | `1` | 集成成员批量 VAE 解码/去噪（`0` 逐成员执行） |
| `SDXL_OFFLOAD_MODE` | `disk` | SDXL 加载方式：`disk`=组件级 GPU 流式+TextEncoder 磁盘 mmap 卸载；`cpu`=旧版整管线 CPU offload |
| `SDXL_OFFLOAD_DIR` | `models/sdxl-inpaint/sdxl-offload-cache` | TextEncoder mmap 卸载缓存目录（首次约 1.9GB，可复用） |

`run_scene` 的 `--no-sd` 使用 LaMa 回退补全；去掉 `--no-sd` 对 Type-2 隐藏带启用分块 SDXL-Inpainting（默认 `SDXL_OFFLOAD_MODE=disk`：UNet/VAE 通过 `device_map` 流式直载 GPU，TextEncoder 用 `accelerate.disk_offload` mmap 到磁盘，降低主机内存占用）。

## 实验结论摘要

- 8 张生成测试集（SlimSAM 对象标尺）：`split` **10/136（7.4%）**、`pair` **.957**、小碎片 0、空层 0；相比参考 5–6 层原版 77/136、.906、碎片 8759 大幅改善。
- 20 张生成图子代理配对视觉评分：最终改进 **80.0 → 81.0（+1.0，10 提升 / 10 持平 / 0 变差）**。
- DAV2-Small 替代 Large 作辅助 `depth_raw`：split 不变、pair −0.002、约 2.2% 标签像素变化，推理快约 6×、显存 1/5.7。
- 耗时（1792×1024 冷启动）：深度 + 三层约 24–30s；LaMa 回退完整流程 38–45s；完整 SDXL+UHD 估算约 180–270s。
- 真实去题字古画 6 幅均分 64.8，主要受装裱边框未裁、大面积留白与淡墨弱轮廓影响。

## 本地测试

`tests/` 仅保存在本地并已加入 `.gitignore`，不随仓库提交；本地保留该目录时可执行：

```bash
python -m unittest discover -s tests -v     # 28 tests, CPU, no model weights

# 可选：生成单图分层色块测试图（测试脚本，不属于生产入口）
python tests/colorblocks.py --image path/to/painting.jpg --out outputs/demo_colorblocks --models-dir models
```

## 已知限制

- SDXL 启用方式：默认 `SDXL_OFFLOAD_MODE=disk` 时 UNet/VAE 直载 GPU、TextEncoder 走 mmap 磁盘卸载；实测加载后主机 RSS 约 0.8GB（复用缓存时峰值约 1.9GB），8GB 显存单块 512 推理峰值约 6.0GB。若主机内存仍吃紧，保留 `--no-sd` 使用 LaMa 回退。
- 真实古画需先裁画心/屏蔽装裱边并处理大面积留白，当前默认在生成图上表现最佳。
- 低纹理雾/湖场景（如 n03/n05/n06/n10）的大矩形色块与直边仍未完全消除。
- 前端为纯静态场景浏览，仅保留场景加载、视图/渲染、左右对照、氛围、运镜与录制；在线提交新图需另行提供处理后端并生成场景目录。

## 许可

第三方模型与数据（Depth Anything V2、Marigold、CLPD、DA3、LaMa、SDXL、SlimSAM；Cleveland Museum CC0 画作等）保留各自许可；模型权重与大型生成数据不随仓库分发。
