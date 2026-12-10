# CAMS 原生网格的 DRCT 年度偏差订正

论文 Figure 3 的常数订正量是 2018 年 CAMS 与原始 DRCT 的平均差（CAMS 减 DRCT）。用原 CAMS 0.1° 网格的 1,626,950 个共同配对计算订正量，四舍五入后为 +28.18 W m⁻²。将完整精度的订正量加到 2019 年的 DRCT GHI 上，FY-4A 和 Bicubic 使用原结果。在同一批 2,735,102 个 2019 年配对上计算各方法的 R²、RMSE、MAE 和 MBE。MBE 为产品减 CAMS，统计包括可能超出绘图范围的有效配对。

## 从逐格归档复现订正参数和评价指标

使用 Python 3.11 或更高版本、NumPy、Matplotlib 和 Times New Roman。将下面的路径换成归档和新输出目录。如果系统未注册 Times New Roman，可通过 --font 指定字体文件。

~~~bash
python evaluation/cams/bias_correction/run_bias_experiment.py --correction additive --input /path/to/data_archive --out outputs/cams_additive
~~~

输入目录包含 `recovery_manifest.json`、`native_daily_pairs/` 和 `provenance/formal_cams_checks/`。最后一项用于对照原日检查点的未订正指标，也可用 `--original-archive` 指定。输出包括完整精度的年度指标、订正系数、两年样本量和早期四面板散点图。该散点图共用 120,000 个抽样配对，随机种子为 60。论文定稿 Figure 3 使用全量配对绘制误差概率密度，入口见 [论文图 3 绘图说明](../../../figures/README.md#图-3--相对于-cams-的-ghi-误差概率密度)。

`bias_experiment.json` 的 `calibration.correction` 记录订正方式。常数订正以 `slope = 1` 和 `intercept_w_m2` 表示。用 `--correction affine` 或省略此参数可复现早期的斜率加截距订正实验，输出应放在另一个目录。

## 恢复并检查配对归档

需要已有正式测试索引、卫星图块、晴空 GHI 和两套原始预测。读取原正式 CAMS 日检查点进行逐日掩膜和统计量核对。已有完整日配对优先复用；已有原始 CAMS 数据块可独立供后续恢复。只有两者均缺失的日期才从公开镜像读取。若已有月度 NetCDF，也可用 --cams-dir 从本地读取。

~~~bash
python evaluation/cams/bias_correction/recover_native_pairs.py --index /path/to/test_patch_index.csv --archive /path/to/formal_cams_results --data-root /path/to/data_archive --out /path/to/data_archive
python evaluation/cams/bias_correction/recover_native_geometry.py --index /path/to/test_patch_index.csv --data-root /path/to/data_archive
python evaluation/cams/bias_correction/verify_experiment_archive.py --data-root /path/to/data_archive --experiment /path/to/new_results/bias_experiment.json
~~~

已有完整日配对时，可单独补齐缺少的原始 CAMS 数据块。命令只处理本地缓存中尚未保存原始块的日期。

~~~bash
python evaluation/cams/bias_correction/fill_raw_cams_cache.py --index /path/to/test_patch_index.csv --data-root /path/to/data_archive
~~~

每个 native_daily_pairs/YYYY-MM-DD.npz 的 values 包含 CAMS、FY-4A、FY-3C、Bicubic 和 DRCT GHI，单位为 W m⁻²。window_end_unix_s 保存对应 UTC 结束时间。同行的 native_daily_geometry 文件以百分之一度整数保存 CAMS 格点中心纬度和经度，并以 SHA-256 绑定配对文件。recover_native_geometry.py 的 read_pairs() 可直接返回带坐标、时刻和物理值的数据帧。cams_native_chunks/ 保存按需读取的 HDF5 数据块及打包参数。对于已有配对而缺少原始数据块的日期，可以用原卫星场的唯一精确匹配补齐坐标。

年度划分记录在 annual_split.csv。验证程序检查各日配对和坐标行数、文件链接、UTC 时次、空间键唯一性、年度计数及留存的 CAMS 原始块与配对值，生成 archive_integrity.json 和 SHA256SUMS.txt。
