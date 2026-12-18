# 测试用古画数据集（浅色背景山水）

来源：**Cleveland Museum of Art Open Access（CC0 1.0，公有领域）**，详情见 `sources.json`。
下载日期：2026-12-18。筛选标准：中国山水画、公有领域 CC0、高清（`print` 版，长边约 3400 px）、画面整体偏亮（浅色纸本 / 绢底，灰度均值 ≥ 155），覆盖立轴 / 册页 / 横卷不同构图与明清单色水墨、浅绛各风格。

| 文件 | 作者 | 作品 | 年代 | 材质 | 尺寸 (px) | 平均亮度 | 馆藏号 | 来源 |
|---|---|---|---|---|---|---|---|---|
| `luzhi_daoist_retreat_138542.jpg` | Lu Zhi (Chinese, 1496–1576) | Daoist Retreat in Mountain and Stream (Landscape after Ni Zan [1301–1374]) | 1567 | hanging scroll; ink on paper | 1554×3400 | 217 | 1962.43 | [clevelandart.org/art/1962.43](https://clevelandart.org/art/1962.43) |
| `wangfu_scholar_retreat_160140.jpg` | Wang Fu (Chinese, 1362–1416) | A Scholar's Retreat amid Autumn Trees | c. 1403 | hanging scroll; ink on paper | 1581×3400 | 156 | 1997.98 | [clevelandart.org/art/1997.98](https://clevelandart.org/art/1997.98) |
| `wangshimin_summer_village_159729.jpg` | Wang Shimin (Chinese, 1592–1680) | Mountain Village Embraced by the Summer | 1659 | hanging scroll, ink on paper | 1662×3400 | 164 | 1997.104 | [clevelandart.org/art/1997.104](https://clevelandart.org/art/1997.104) |
| `wangjian_pines_cloudy_valley_159730.jpg` | Wang Jian (Chinese, 1598–1677) | Shade of Pines in a Cloudy Valley | 1660 | Hanging scroll; ink on paper | 1508×3400 | 181 | 1997.105 | [clevelandart.org/art/1997.105](https://clevelandart.org/art/1997.105) |
| `badashanren_after_guo_zhongshu_132908.jpg` | Bada Shanren (Chinese, 1626–1705) | Landscape after Guo Zhongshu | c. 1680–1705 | Hanging scroll; ink on paper | 1468×3400 | 170 | 1955.36 | [clevelandart.org/art/1955.36](https://clevelandart.org/art/1955.36) |
| `wangyuanqi_after_ni_zan_132016.jpg` | Wang Yuanqi (Chinese, 1642–1715) | Landscape after Ni Zan | 1707 | Hanging scroll; ink and light color on paper | 1905×3400 | 188 | 1954.583 | [clevelandart.org/art/1954.583](https://clevelandart.org/art/1954.583) |
| `lishizhuo_landscape_130219.jpg` | Li Shizhuo (Chinese, c. 1690–1770) | Landscape after Jing Hao and Guan Tong | 1700s | hanging scroll; ink on paper | 1753×3400 | 200 | 1952.588 | [clevelandart.org/art/1952.588](https://clevelandart.org/art/1952.588) |
| `shitao_spring_mist_jiangnan_131335.jpg` | Shitao (Chinese, 1642–1707) | Spring Mist over Jiangnan | 1697 | Hanging scroll; ink and light color on paper | 2722×3400 | 182 | 1954.126 | [clevelandart.org/art/1954.126](https://clevelandart.org/art/1954.126) |
| `zhashibiao_landscape_album_132920.jpg` | Zha Shibiao (Chinese, 1615–1698) | Landscape Album in Various Styles: Landscape after Ni Zan | 1684 | Album leaf, ink on paper | 3400×2161 | 188 | 1955.37.1 | [clevelandart.org/art/1955.37.1](https://clevelandart.org/art/1955.37.1) |
| `minzhen_river_landscape_152832.jpg` | Min Zhen (Chinese, 1730–after 1788) | River Landscape | 1788 | album leaf, ink on paper | 2183×3400 | 228 | 1985.71.8 | [clevelandart.org/art/1985.71.8](https://clevelandart.org/art/1985.71.8) |
| `minzhen_after_ma_yuan_152827.jpg` | Min Zhen (Chinese, 1730–after 1788) | Landscape in the Manner of Ma Yuan | 1788 | album leaf, ink on paper | 2179×3400 | 201 | 1985.71.3 | [clevelandart.org/art/1985.71.3](https://clevelandart.org/art/1985.71.3) |
| `minzhen_after_mi_fu_152828.jpg` | Min Zhen (Chinese, 1730–after 1788) | Landscape after Mi Fu | 1788 | album leaf, ink on paper | 2183×3400 | 193 | 1985.71.4 | [clevelandart.org/art/1985.71.4](https://clevelandart.org/art/1985.71.4) |
| `dongqichang_mt_qingbian_149791.jpg` | Dong Qichang (Chinese, 1555–1636) | Mt. Qingbian | 1617 | hanging scroll; ink on paper | 1163×3400 | 188 | 1980.10 | [clevelandart.org/art/1980.10](https://clevelandart.org/art/1980.10) |

说明：
- 文件名为 `<作者拼音>_<题名简写>_<CMA object id>.jpg`，保留博物馆 `print` 原始 JPEG；原始 URL 形如 `https://openaccess-cdn.clevelandart.org/<馆藏号>/<馆藏号>_print.jpg`。
- 亮度指标为 8-bit 灰度均值（0–255），越高表示背景越浅。
- 其余有浅色候选（未下载）：`149413`、`139830`、`129861`、`139831`、`173644`、`173574` 等为深色绢本，`113945`、`130361`、`135964` 等为长手卷（可裁局部使用）。

用法示例：`python -m pipeline.run_pipeline assets/raw/test_set/<文件> --model models/Depth-Anything-V2-Small-hf --out outputs/<name>`
