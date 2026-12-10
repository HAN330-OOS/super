# 论文绘图

从仓库根目录运行。Python 依赖见 [requirements.txt](requirements.txt)，渲染需要 Times New Roman。输出目录放在本地 `outputs/`。论文图的模板、正式结果数组和原始卫星数据单独归档。

~~~bash
python -m pip install -r figures/requirements.txt
~~~

## 图 1 · DRCT 架构

输入是调整标签前的架构图 `figure1_before_edits.pdf`。在非 Windows 系统通过 `--font` 和 `--bold-font` 指定对应字体文件。输出目录需要是新目录。

~~~bash
python figures/draw_figure1.py --source-pdf external_data/paper_figures/figure1_before_edits.pdf --output-dir outputs/paper/figure1
~~~

## 图 2(a–b) · FY-3C 参考下的 GHI 密度散点

使用正式输出目录中的 `ghi_scatter_data.npz`、运行记录、完整测试指标与校验报告。脚本使用原始散点，重新计算 Viridis 密度着色。测试 CSV 默认使用仓库的正式索引。

~~~bash
python figures/draw_figure2_viridis.py --run-dir /path/to/formal_run --samples-root /path/to/samples --output-dir outputs/paper/figure2
~~~

## 图 2(c) · CSI 对比

`--selected-dir` 指向正式十样本的导出目录，里面有 `selected_csi_data.npz`、选样记录和校验过的原图。`--template` 指定原版式 PDF。`--current-pdf` 指定改用分位数色标之前的 CSI 图。

~~~bash
python figures/draw_figure3_quantiles.py --run-dir /path/to/formal_run --samples-root /path/to/samples --selected-dir /path/to/selected_examples --template external_data/paper_figures/figure45_4rows.pdf --current-pdf external_data/paper_figures/figure3_before_quantiles.pdf --output-dir outputs/paper/figure2_csi
~~~

四行依次显示 FY-4A、Bicubic、DRCT 和 FY-3C。所有图块使用同一组分位数色标，图像数据按正式选样记录读取。

## 图 1 和图 2 · 定稿版式

将已经合成的架构图和 FY-3C 对比图排成定稿规格。输入为论文制图归档中的单页版式 PDF，对应 180 × 130.712 mm 的图 1 和 125 × 120.976 mm 的图 2。图 2 输入已包含上方两张密度散点图和下方十组 CSI 样本。脚本保留原图的绘图内容，按 Times New Roman 重新排印标签，输出宽 160 mm 的矢量 PDF，普通文字 8 pt，上下标 6 pt。其他系统可用 `--font-dir` 指定含 `times.ttf`、`timesbd.ttf` 和 `timesi.ttf` 的目录。

~~~bash
python figures/format_figures_1_2.py --figure1 /path/to/figure1_layout.pdf --figure2 /path/to/figure2_layout.pdf --out outputs/paper/final_figures
~~~

## 图 3 · 相对于 CAMS 的 GHI 误差概率密度

左图比较 FY-4A 和 DRCT，右图比较加性订正前后的 DRCT。输入使用 CAMS 原生 0.1° 网格归档中的 `native_daily_pairs/` 和常数订正实验的 `bias_experiment.json`。报告记录用 2018 年配对估计的偏差订正量。脚本读取 2019 年全部共同有效配对，核对误差统计，并以 1 W/m² 分箱、10 W/m² 高斯带宽绘制概率密度。虚线标记 MBE，右图的订正曲线按固定偏差量平移。

~~~bash
python figures/draw_figure3_cams.py --pairs /path/to/cams_archive/native_daily_pairs --additive-report /path/to/cams_additive/bias_experiment.json --out outputs/paper/figure3
~~~

输出 `figure3.pdf` 和 `figure3_preview.png`。PDF 宽 160 mm，Times New Roman 正文 8 pt、上标 6 pt。PNG 为 600 dpi。在其他系统上用 `--font` 指定 Times New Roman 常规体文件。配对归档和订正报告的生成方法见 [CAMS 订正说明](../evaluation/cams/bias_correction/README.md)。
