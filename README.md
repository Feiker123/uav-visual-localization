# AnyVisLoc 简单几何定位（PyCharm 工程）

用**尽量简单的几何**完成无人机图像的绝对视觉定位：在带 DSM 的 2.5D 参考图上检索 → 局部特征匹配 → 把二维匹配点抬升为三维 → PnP 求位姿。

这是上一份调研报告《用简单立体几何拟合二维图像》的工程落地：同一组匹配点，分别用**相似变换**、**平面 PnP**、**DSM-PnP** 三种假设求解，直接量化“高程信息值多少”；在此基础上再加一个**渲染拟合**分支（render-and-compare），按位姿把 DSM + 正射图渲染成查询视角，用梯度幅值残差做局部光度精化。

- 目标数据集：AnyVisLoc（UAV 低空多视角绝对定位基准，[论文 arXiv:2503.10692](https://arxiv.org/abs/2503.10692)，[官方仓库](https://github.com/UAV-AVL/Benchmark)）
- 不依赖 GPU、不训练模型；4 种几何基线约 0.38 s/帧，加入渲染拟合后约 0.84 s/帧（2000×1500 参考图，CPU）
- 内置合成场景，**没有任何数据也能先跑通全流程**

---

## 1. 方法

```
查询图像 + 内参 + 高度/偏航先验
        │
        ├─(1) 偏航补偿：按 yaw 转正，消除正射图与航拍图的旋转差
        │
        ├─(2) 粗检索：多尺度 NCC 模板搜索（参考图金字塔）
        │        → 候选中心 (col,row) 与尺度 s
        │
        ├─(3) 精匹配：候选窗口内 SIFT/ORB + ratio test + 相似变换 RANSAC
        │        → N 对 (图像像素, 参考图像素)
        │
        └─(4) 五种“拟合”并列求解
                 template        直接用检索窗口中心
                 sim             相似变换反投影查询主点
                 pnp_plane       高程取区域中位数 → PnP
                 pnp_dsm         DSM 双线性抬升 → PnP
                 render_compare  从 pnp_plane/pnp_dsm 中选优作初值，渲染 DSM+正射图，
                                 最小化与查询图的梯度幅值残差（局部 6-DoF 精化）
                        │
                        └─ 水平定位误差 A@T、旋转误差、耗时
```

关键设计：

| 决策 | 原因 |
|---|---|
| 检索前按 yaw 转正 | 正射图北向上，航拍图带偏航；NCC 对旋转极敏感。实测不转正时相关性从 0.78 掉到 0.18 |
| 用中心区/整幅做模板 | 天底视角下查询与正射图近似相似变换，模板匹配本身就是强基线 |
| PnP 用全部 ratio-test 匹配 | 相似变换的内点偏向近地平面，直接沿用会低估起伏影响 |
| 并列四种几何基线 | 让“DSM 是否值得”成为可测量的量，而不是信仰 |
| 渲染拟合锁定 Z、校正主点 | 天底视角下高度与尺度近乎退化；缩小时主点需按像素中心平移，否则光度最优位姿会偏约 0.3 m |

---

## 2. 快速开始

```bash
cd anyvisloc_loc
pip install -r requirements.txt

# 生成合成场景并跑通全流程（约 10 秒）
python run.py demo --out outputs/demo
```

输出：

```
outputs/demo/
├── data/                 # 正射图、DSM、查询图、queries.csv
├── demo_config.yaml
└── outputs/
    ├── results.csv       # 每张图 × 每种方法一行
    ├── summary.json      # A@T、分位数、耗时
    └── accuracy_curve.png
```

在 8 张合成查询图（天底、随机关卡、高程起伏 0–22 m）上的结果：

| 方法 | A@1m | A@3m | 中位误差 | 旋转误差 | 说明 |
|---|---:|---:|---:|---:|---|
| template | 75.0% | 100% | 0.35 m | – | 仅检索中心，量化到 0.4 m 网格 |
| sim | 100% | 100% | 0.22 m | – | 相似变换，天底条件下很强 |
| pnp_plane | 12.5% | 25.0% | 11.04 m | 6.64° | 平地假设被起伏拖累 |
| pnp_dsm | 75.0% | 100% | 0.30 m | 0.15° | DSM 抬升 + PnP |
| render_compare | 75.0% | 100% | 0.30 m | 0.14° | 渲染 + 梯度精化；合成数据上 PnP 已接近光度局部最优 |

> 这是**合成数据**上的受控结果，用来说明机制，不代表真实 AnyVisLoc 精度。真实数据请以第 4 节流程实测。

---

## 3. 在 PyCharm 中运行

1. **打开工程**：`File → Open`，选择 `anyvisloc_loc` 目录。
2. **配置解释器**：`Settings → Project → Python Interpreter → Add Interpreter → Virtualenv`，
   然后 `pip install -r requirements.txt`（Python 3.8–3.12 均可；已在 3.8.5 / OpenCV 4.6 验证）。
3. **标记源码根目录**：右键 `src` → `Mark Directory as → Sources Root`。
   （或执行 `pip install -e .`，二选一。）
4. **新建运行配置**：`Run → Edit Configurations → + → Python`
   - Script path：`<项目根>/run.py`
   - Parameters：`demo --out outputs/demo`
   - Working directory：`<项目根>`
5. **运行测试**：右键 `tests` 目录 → `Run 'pytest in tests'`，应有 14 项通过。

`run.py` 会自动把 `src` 加入 `sys.path`，因此不装包也能直接运行。

---

## 4. 接入 AnyVisLoc 真实数据

### 4.0 官方 NPZ 发布包（推荐）

官方发布包是 `Lxx_reference.json + aerial_map.png + aerial_dsm.npy + Lxx_####.npz`
的格式，本工程已内置适配层，无需生成清单：

```bash
# 单场景、前 50 张
python run.py npz --root "D:/data/anyvisloc_data" --scene Scene_01 \
    --mode aerial --map-scale 2 --limit 50 --out outputs/Scene_01_pilot

# 全场景、可中断续跑（每张图处理完立即写 CSV）
python scripts/run_anyvisloc_scene.py \
    --root "D:/data/anyvisloc_data" --scene Scene_01 --mode aerial \
    --map-scale 2 --methods template,sim,pnp_plane,pnp_dsm,render_compare \
    --out outputs/Scene_01_aerial
```

约定（与官方 `docs/GROUND_TRUTH.md`、`avl_utils.py` 对齐）：

| 项 | 处理 |
|---|---|
| 坐标 | 参考图左上角为原点，`col = x/res`、`row = y/res`（行方向与 +y 同向） |
| 真值 | `xyz` 是**相机中心**，水平误差直接与它比较 |
| 偏航 | 官方 `euler_deg[2]` 与工程“影像转正角”方向相反：检索用 `-yaw`，位姿先验用 `+yaw` |
| 畸变 | 读取 `dist` 后先用 `cv2.undistort` 去畸变，内参不变 |
| 大图 | 正射图默认 1/2 降采样（本场景 0.64 m/px），DSM 保持原生分辨率并单独记录仿射，避免把 2 GB 全分辨率图读入内存 |

`--map-scale 2` 是本机 8 GB 内存下的折中：Scene_01 的航测图全分辨率约 2 GB，
1/2 降采样后灰度图约 171 MB；DSM 约 71 MB。

### 4.1 先探测目录

```bash
python run.py inspect --root D:/data/AnyVisLoc --depth 3
```

会打印目录树、扩展名统计、CSV 表头、首张图的 EXIF/XMP 字段（GPS、相对高度、云台偏航）。
**官方仓库在不同版本间目录结构有差异，请以这一步的实际输出为准。**

### 4.2 生成查询清单

```bash
python scripts/make_manifest.py --root D:/data/AnyVisLoc --images images --out D:/data/AnyVisLoc/queries.csv
```

- 内参：优先 `--camera-json`（`{"DJI_0001.JPG": [fx,fy,cx,cy]}`），否则按 `--hfov` 估算；
- 高度/偏航：从 EXIF 与 DJI XMP 读取，缺的留空，可在 CSV 里补；
- `gt_x / gt_y` 留空，若有官方真值表按 `name` 合并。

CSV 最少需要这些列（列名可在配置里重映射）：

```csv
name,image,fx,fy,cx,cy,altitude,gt_x,gt_y,yaw
DJI_0001,images/DJI_0001.JPG,1420.5,1420.5,960,540,120.0,500123.4,3999876.5,37.2
```

### 4.3 填写配置

复制 `configs/anyvisloc.example.yaml`，改三处：`dataset.root`、`dataset.map.ortho/dsm`、`dataset.queries.manifest`。

- GeoTIFF 且装了 `rasterio`：仿射自动读取，`resolution/origin` 可留空；
- 没装 `rasterio`：提供 `.tfw` 世界文件，或手填 `resolution` + `origin`（左上角 UTM 坐标）；
- DSM 以厘米存储时把 `dsm_scale` 设为 `0.01`。

### 4.4 运行

```bash
python run.py run --config configs/anyvisloc.yaml --limit 50 --vis
```

`--vis` 会把每张图的匹配内点画在查询图上，存到 `outputs/.../vis/`，便于排查检索错位。

### 4.5 实测结果：Scene_01 全场景（1846 张）

CPU 单机、无学习特征，参考图 0.32 m/px、DSM 1.98 m，俯仰 0–57.5°：

| 方法 | A@1m | A@3m | A@5m | A@10m | A@20m | 中位 (m) | P90 (m) | 旋转 (°) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| template | 0.7 | 4.3 | 8.1 | 9.0 | 10.3 | 89.32 | 6638 | – |
| sim | 2.2 | 7.6 | 8.2 | 9.1 | 10.6 | 49.44 | 119.3 | – |
| pnp_plane | 8.2 | 31.9 | **45.7** | 53.3 | 55.3 | **2.81** | 10.0 | 166.3 |
| pnp_dsm | 2.0 | 11.3 | 19.8 | 34.6 | 40.1 | 7.49 | 183.0 | 166.5 |
| render_compare | 7.2 | 32.0 | 45.1 | 53.1 | 55.1 | 2.84 | 12.0 | **19.2** |

对照官方（全库 25 场景、约 1.8 万张）：NCC + SP+LG Top1 为 7.5/9.8/11.4；
最强 CPU 基线 CAMP + SIFT + Top5 重排序为 52.5/64.5/70.8；学习特征全管线为 74.1/87.7/94.2。
本工程比最强 CPU 基线低 6.8 点，比全管线低 28.4 点。旋转误差 166° 是 PnP 落在镜像解，
不代表真实姿态精度；渲染拟合把它修正到 19.2°。

失败集中在检索：1122 张得到位姿，724 张在候选窗内 SIFT 零匹配（重复农田纹理导致的「落错田块」）。
分俯仰看，平面 PnP 的 A@5 从 0–10° 的 65% 降到 20–30° 的 33%、30–45° 的 14%，
零匹配率从 26%（0–10°）升到 55%（20–30°）、70%（30–45°）。检索尺度先验已加入
cos(pitch) 俯仰项（合成实测最优乘子 ≈ cosβ），但大俯仰下的高阶透视形变无法用相似
变换表达，检索的 NCC 失去区分度（正确 0.52 vs 错误 0.51），仍是主要误差来源。

完整图表与对比见 [`results/Scene_01_aerial_v3/`](results/Scene_01_aerial_v3/)（`metrics.csv`、
`accuracy_curve.png`、`pitch_breakdown.png`、`error_vs_pitch.png`、`compare_a5.png`）。

```bash
python scripts/analyze_scene.py --results outputs/Scene_01_aerial_v3/results.csv \
    --out outputs/Scene_01_aerial_v3
```

---

## 5. 输出与指标

`results.csv` 每行是「一张图 × 一种方法」：

| 列 | 含义 |
|---|---|
| `ok` | 是否得到有效位姿 |
| `x, y, z` | 估计的相机中心（世界坐标/UTM） |
| `err_xy` | 与 `gt_x/gt_y` 的水平距离（米） |
| `err_rot` | 与“偏航 + 天底”假设真值的旋转差（度） |
| `n_matches / n_inliers` | ratio-test 匹配数 / 相似变换内点数 |
| `score` | 检索 NCC 得分 |
| `ncc` | 渲染拟合的光度一致性（仅 render_compare 有值） |
| `runtime_ms` | 该图总耗时均摊到每种方法 |

汇总指标与论文一致：`A@T = 误差 ≤ T 的查询占比`，阈值默认 1/3/5/10/20 m。失败的查询计入失败，不剔除。

AnyVisLoc 论文提出的检索指标 **PDM@K 本工程未实现**；若需要，可在 `evaluate.py` 里按论文公式补充。

---

## 6. 已知局限

1. **近天底假设**。检索的尺度模型已按天底角 pitch 乘 `cos(pitch)` 修正尺度先验（`retrieval.expected_scale`，合成实测最优乘子约等于 cosβ）。但对大倾角影像，透视形变无法用单一相似变换描述，仍需单应检索或已知初始姿态，当前实现会明显退化。
2. **依赖偏航先验**。没有 yaw 时检索会失败；可扩展为 {0°,90°,180°,270°} 四向搜索，代价是 4 倍耗时。
3. **无学习特征**。SIFT/ORB 在昼夜、季节、强视角变化下弱于 SuperPoint/LightGlue/RoMa。可把 `features.py` 的检测器替换为 LightGlue，接口不变。
4. **未做视图选择与重排序**。只取检索前 3 个候选逐一匹配，没有论文中的 Top-K 重排序策略。
5. **官方数据格式已支持，但倾斜视角仍是瓶颈**。`io/anyvisloc_npz.py` 直接解析官方发布包；实测在 Scene_01（航测图 0.32 m/px、俯仰 0–42°）上，相似变换模板检索对 20° 以上的倾斜影像会明显退化——同一套农田/道路纹理在 10 km² 范围内高度重复，粗检索容易命中错误位置，后续 SIFT 也随之失败。这是当前方法最主要的误差来源。可用 `scripts/diagnose_dsm.py` 排查 DSM 对齐。
6. **DSM 精度决定上限**。论文指出 <1 m 的 DSM 对强起伏场景是刚需；30 m 的 ALOS DSM 只能做粗定位。
7. **渲染拟合是局部精化**。它从 PnP 解出发，能纠正 1 m / 0.5° 量级的误差；遇到光度局部极大（重复纹理、PnP 倾角误差较大）会停在原地。渲染不做遮挡测试；优化目标是**梯度幅值残差**（对正射图 vs 原始照片的辐射差异稳健，真实数据上 NCC 只有 ~0.03 的噪声、不可用），用高斯-牛顿数值雅可比求解。参数在配置的 `render` 段：`scale`（渲染分辨率比例）、`passes`、`pos_step`、`rot_step_deg`、`free_z`。

---

## 7. 目录结构

```
anyvisloc_loc/
├── run.py                     # PyCharm 直接运行入口
├── pyproject.toml / requirements.txt
├── configs/anyvisloc.example.yaml
├── scripts/make_manifest.py   # 扫描图像 → queries.csv
├── scripts/run_anyvisloc_scene.py  # 官方 NPZ 单场景批量运行（增量写盘、可续跑）
├── scripts/analyze_scene.py   # 结果汇总：指标表、分俯仰图、官方对比
├── src/anyvisloc_loc/
│   ├── cli.py                 # inspect / demo / run / evaluate
│   ├── config.py              # YAML → dataclass
│   ├── geo.py                 # 仿射、DSM 采样、相机模型
│   ├── io/                    # 栅格读取、CSV 清单、EXIF、官方 NPZ 适配
│   ├── retrieval.py           # 多尺度 NCC 检索
│   ├── features.py            # SIFT/ORB + RANSAC 相似变换
│   ├── lift.py                # 2D → 3D（dsm / plane / zero）
│   ├── pnp.py                 # PnP-RANSAC、旋转误差
│   ├── render.py              # 按位姿渲染 DSM+正射图，梯度残差高斯-牛顿精化
│   ├── pipeline.py            # 五种方法编排
│   ├── evaluate.py            # A@T、分位数、曲线
│   ├── synth.py               # 光线投射合成场景
└── tests/                     # 14 项，约 15 秒
```

---

## 8. 参考

- Ye et al. *Exploring the Best Way for UAV Visual Localization under Low-Altitude Multi-View Observation Condition: A Benchmark.* CVPR Findings 2026. [arXiv](https://arxiv.org/abs/2503.10692) · [代码/数据](https://github.com/UAV-AVL/Benchmark)
- Hirschmüller. *Stereo Processing by Semiglobal Matching and Mutual Information.* TPAMI 2008.
- Schönberger et al. *Pixelwise View Selection for Unstructured Multi-View Stereo.* ECCV 2016（COLMAP 的 PatchMatch MVS）。
