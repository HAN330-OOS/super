# CAMS 太阳辐照度格网验证

本流程在 2018 年 5 月至 2019 年 12 月的固定测试集上对比 FY-4A、FY-3C、Bicubic 和未经偏差订正的 DRCT。参考数据为 [CAMS v4.6 rev2 全天空太阳辐射格网](https://ads.atmosphere.copernicus.eu/datasets/cams-gridded-solar-radiation?tab=overview)。结果衡量与 CAMS GHI 的一致性。

## 匹配与评价

1. CAMS 的 15 分钟辐照量以 Wh/m² 存储。解码后乘以 4，得到窗口平均 GHI，单位为 W/m²。使用原测试索引的 FY-4A 扫描窗口结束时刻，在 UTC 时间轴上读取对应的 CAMS 窗口。
2. 在 FY-3C 的 0.01° 网格上，每个像元中心使用其所在 CAMS 0.1° 格子的参考值。FY-4A 使用正式图块原有的低分辨率采样锚点，Bicubic 和 DRCT 的 CSI 乘以各自同位置的对齐晴空 GHI。四种方法共用有效像元掩膜。
3. 在 CAMS 原生网格上另算一组结果。同一扫描窗口内，只有覆盖完整且四种方法均有效的 100 个 FY-3C 像元中心参与格内求均值。横跨图块的 CAMS 格子合并后只计一次。
4. 两种尺度均沿用正式 GHI 指标定义。MBE 为产品值减 CAMS 参考值。散点图从原测试像元位置用固定随机种子 60 抽样，再应用同一个有效像元掩膜。表中指标使用全部共同有效配对。

## 运行

在仓库根目录使用 Python 3.10 或更高版本。输入包括已归档的卫星样本、正式 DRCT 与 Bicubic CSI、对齐晴空 GHI 和正式运行元数据。先安装依赖。

```bash
python -m pip install -r evaluation/cams/requirements.txt
```

已有校验通过的 `test_patch_index.csv` 时可直接运行验证。该索引记录图块网格、NPZ 中的行号、扫描窗口和归档文件路径。

```bash
python evaluation/cams/evaluate.py --index /path/to/test_patch_index.csv --batched-mirror --workers 4
```

程序默认在正式 DRCT 导出目录查找 `bicubic_prediction_csi.npy`。文件在其他目录时加 `--bicubic-csi /path/to/bicubic_prediction_csi.npy`。可用 `--day 2018-08-01 --out outputs/cams_smoke` 单日核对入口，再运行全量。公开镜像按需读取 CAMS 数据。若已有同一版本和元数据结构的 NetCDF 文件，可用 `--cams-dir /path/to/cams_files`，文件名为 `YYYY-MM.nc` 或 `v4.6_ghi_YYYY_MM.nc`。

需要重建索引时，将 [config.example.json](config.example.json) 复制为 `evaluation/cams/config.json`，用实际归档路径替换示例路径，然后运行以下命令。配置中的 `output_dir` 用于写出索引及其校验报告。

```bash
python evaluation/cams/prepare_test_index.py build
python evaluation/cams/evaluate.py --config evaluation/cams/config.json --batched-mirror --workers 4
```

`prepare_test_index.py locate` 和 `extract` 可检查图块覆盖和卫星像元值。需要重新导出 Bicubic CSI 时，可在建立索引后用 `export_bicubic_full.py --config evaluation/cams/config.json --output-dir /path/to/new_bicubic_output`，该入口使用 `opencv-python==5.0.0.93`。

## 输出

默认输出目录为 `outputs/cams/`。同一输入、同一输出目录下重复运行会复用已完成日期的检查点。

| 文件 | 内容 |
| --- | --- |
| `metrics.csv` | 两种空间尺度各四组指标和共同配对数 |
| `coverage.csv` | 每个测试图块的 CAMS 有效像元数和四种方法的共同有效像元数 |
| `figure2_cams.png`、`figure2_cams.pdf` | Bicubic 和 DRCT 相对 CAMS 的散点图 |
| `figure2_cams_pairs.npz` | 复画散点图用的像元位置、CAMS、Bicubic 和 DRCT GHI |
| `summary.json` | 匹配图块、有效像元、完整原生格子和散点样本数 |


## DRCT 年度偏差订正与论文 Figure 3

论文 Figure 3 使用 2018 年原生 CAMS 网格配对估计常数订正量，并用 2019 年的共同配对评价。有完整逐日配对归档时，可复用本地数据。先核对 [年度订正报告](bias_correction/README.md)，再用 [Figure 3 绘图脚本](../../figures/draw_figure3_cams.py) 从 2019 年全量配对绘制误差概率密度。命令见 [绘图说明](../../figures/README.md)。
