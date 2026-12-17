"""古画立体浏览 · 离线烘焙管线。

各模块既可作为库导入（``from pipeline import depth_optimize``），也可通过
``python -m pipeline.<模块> --help`` 单独运行：

    run_pipeline        主入口：深度 → 优化 → 分层 → 定序 → scene 资产
    depth_infer         Depth Anything V2 深度推理
    depth_optimize      墨色 / 留白先验 + 自适应融合 + 法线图
    ink_prior           第一版墨色先验（消融对照）
    ink_layers          SLIC 墨色区域分层
    layer_order         触地点定序
    build_three_layers  三层剪纸素材（近 / 中 / 远 RGBA）
    render_stage        三层展台效果图
    render_sideview     三层侧视立牌图
    common              公共工具（归一化 / 滤波 / 可视化 / 读取）
"""

__version__ = "0.2.0"
