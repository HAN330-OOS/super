# CAMS 原生网格的 DRCT 年度线性偏差订正

在原 CAMS 0.1° 全测试集的共同有效格子—扫描窗口上，用 2018 年配对拟合普通最小二乘模型 G_corrected = a × G_DRCT + b。只把固定的 a、b 应用到 2019 年的 DRCT。FY-4A 和 Bicubic 沿用原结果。在同一批 2019 年配对上，用 CAMS 为参考计算 R²、RMSE、MAE、MBE。MBE 的方向为产品减 CAMS。评价使用全量，包括可能超出图示范围的有效值。

## 从已保存的逐格数据复算

使用 Python 3.11 或更高版本、NumPy、Matplotlib 和 Times New Roman。将下面的路径换成归档和新输出目录。如果系统未注册 Times New Roman，可通过 --font 指定字体文件。

~~~bash
python evaluation/cams/bias_correction/run_bias_experiment.py --input /path/to/data_archive --out /path/to/new_results
~~~

输入目录包含 recovery_manifest.json、native_daily_pairs/ 和 provenance/formal_cams_checks/。最后一项用于对照原日检查点的未订正指标。也可以用 --original-archive 指定旧 CAMS 运行目录。输出包括完整精度的年度指标、系数、两年样本量、四张共用抽样的 Figure 3、600 dpi PNG 和绘图输入。图使用共享的高斯核密度带宽和 viridis 归一化，随机种子为 60。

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
