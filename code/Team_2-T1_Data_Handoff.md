# 2-T1｜Xinshu Yu 的数据交接与 PCA 任务

NYU · Machine Learning in Financial Engineering · Project 2 · Rui Geng & Xinshu Yu

请把这份文件作为执行指令，在 Xinshu 的本地项目里实际读取数据、编写并运行处理脚本、检查输出。**先交付 A 的四张表，估值和 PCA 都不阻塞 A。** 如果你只有本文、无法访问项目文件，请先向 Xinshu 索取缺少的输入，明确说明未执行的部分。

## 工作边界

- Xinshu 负责基础行情、历史成分与行业、退市事件、基准、估值代理和 PCA。Rui 负责 13 个特征、成交模拟、标签、横截面标准化、共享训练代码、原始特征实验和统一回测。
- 先读 `00_先读_项目数据说明.txt`、`Data Audit 2026-12-08/Data Audit Report.html` 第四至八节、`实验/01_月末底表/monthly_panel_base.csv` 和生成脚本。复用已有审查结果，无需从头再审 36 张表。原始目录为 `WRDS数据_2004-2025/`。若目录名不同，按文件名定位。
- 下文是团队约定。教授原始要求见 `ML_Portfolio_Construction_Overview.docx`。保留原始文件和审查结果，不覆盖，不把受许可限制的 WRDS 数据发到公开仓库。

## A｜先交付四张基础表

在新目录 `handoff_xinshu/` 下输出 `data/`、`scripts/`、`checks/` 和 `README.md`。脚本使用相对路径，注明依赖、运行顺序和重建命令。表名如下，优先 Parquet，无相应依赖时用 UTF-8 CSV 或 CSV.GZ。列名用小写英文，日期为 YYYY-MM-DD，PERMNO 用整数，GVKEY、CIK、SIC 用字符串保留前导零。收益用小数，0.01 表示 1%。缺失值保留为空，原始状态码按字符串保留，避免把字面量 NA 自动吞掉。按主键排序并检查唯一性。

### 1. `universe_monthly` · 每个实际成分证券每月一行

- 主键为 `permno, signal_date`。另含 `month, siccd, ff12, industry_status, signal_status`。month 为 YYYY-MM，ff12 用行业编号，两个状态列分别说明行业匹配和信号日交易状态，附取值说明。
- 从已有月末底表取键，用 `sp500_constituents_daily_2004_2025.csv.gz` 核实市场月末实际名单。保留所有成分行，包括缺行业或后续退出者。不要用下一月是否仍在指数、未来收益是否存在、未来能否成交筛选。
- 按 `crsp_security_name_history.csv.gz` 中有效期匹配当时的 SIC，再按 `ff12_sic_ranges.csv` 映射 FF12。缺失或冲突单列记录，不用今天的分类回填。只依据当时已知信息标记信号状态，事后获知的退市原因不得进入特征。

### 2. `daily_market` · 完整日行情

来源为 `crsp_stock_daily_2004_2025.csv.gz`。主键为 `permno, date`，保留 2004–2025 年入选前和退出后的记录。按下表重命名，暂不计算滚动特征。

| 交付列 | CRSP 原字段 | 约定 |
|---|---|---|
| permno, date | PERMNO, DlyCalDt | 证券与交易日 |
| price_usd, close_usd, price_flag | DlyPrc, DlyClose, DlyPrcFlg | 保留原价和来源，报价或退市估值不能直接当成交价 |
| ret_total, ret_ex_div, ret_missing_flag | DlyRet, DlyRetx, DlyRetMissFlg | 含息、不含息日收益及原始缺失码 |
| volume_shares, shares_out_thousands | DlyVol, ShrOut | 股、千股 |
| cum_price_factor, cum_share_factor | DlyCumFacPr, DlyCumFacShr | 累计复权因子原值 |
| trading_status, delist_flag | TradingStatusFlg, DlyDelFlg | 交易状态、专属退市行标记 |

重复键先比较行情、收益、因子及状态。完全相同的记录可合并，存在冲突时输出明细和解决依据，不能直接取第一条。不要填零、前向填充收益或删掉退市专用行。

### 3. `delisting_events` · 退市事件及对账

- 从 `crsp_delistings_2004_2025.csv.gz` 提取 `permno, delistingdt, deldlydt, delret, delretmisstype, delactiontype, delpaymenttype, delpermno`。以 `permno, delistingdt` 核查唯一性，异常保留明细。
- 新增 `daily_event_ret, reconciliation_status, review_note`。按 PERMNO 和 deldlydt 匹配日表专用行，分别标明已在日表体现、缺收益、无法匹配或金额冲突。不要在日收益上再叠加一次 delret。退市生效、收益入账、指数移出是三件不同的事。
- 复用审查目录 `results/market_missing_labels_in_sample.csv` 与 `market_cross_month_delisting.csv`。交代完整样本的 54 条缺次月档案收益记录，以及 59 个跨月事件中差异超过 0.5 bp 的 57 条。两类清单可能重叠，分别对账。对缺收益或仅有估值的事件保留证据，交 Rui 决定持仓处理。

### 4. `benchmark_daily` · 逐日基准

主键为 `date`。从市场目录主层的 `sp500tr_daily_2004-2025.csv` 和 `ff3_daily_2004-2025.csv` 合并 `sp500_total_ret, mkt_excess_ret, rf_ret, mkt_total_ret`。保留日期不匹配清单。核对市场总收益等于市场超额收益加无风险收益，避免二次除以 100。Rui 会按实际持有期复合并自行构建等权基准。

### A 的验收与交接

将下列检查写入 `checks/summary.md`，异常逐行另存 CSV。以下是原包对照数，若不同请查明差异，不要强制凑数。

- 月末底表应为 264 个月、132,557 行、975 个 PERMNO，主键无重复，与逐日名册月末键的双向差集为空。基准日历应有 5,535 个交易日。
- 2006-01 至 2025-10 有 238 个信号月、119,551 个成分证券月，尚未筛特征。按下一交易日连接行情后主表行数应保持不变。原始连接曾多出 18 行，重点查重复键。该区间有 45 条缺次自然月档案收益，单列其成交日状态，不能据此提前删股。
- 汇报各表日期范围、行数、主键冲突、关键字段缺失数、行业匹配率和未解决事件。保存输入输出 SHA-256、字段映射和单位。交付四张表、可复跑脚本及检查结果，先通知 Rui 可以接入。

## B｜A 交付后独立完成估值代理

输出 `valuation_monthly`，与月末底表同键、同覆盖。字段为 `permno, signal_date, gvkey, fiscal_period_end, public_date, available_date, bm, ep, valuation_status`。

- 复用审查包 `finance_audit.py` 的有效期连接和 SEC 原报匹配。公开日取申报日和接受日较晚者，从其后第一个交易日起可用。只匹配当时已公开、距信号日不超过 185 天的最新合格报表。保留财务来源和多股类处理记录。
- B/M 用 CEQQ 除以信号日公司普通股合计市值，E/P 用连续四个已披露季度 NIQ 之和除以同一市值。统一百万美元和千美元，避免重复统计公司股类。缺失保留并标明原因。
- 标明这是可能含事后重述的估值代理，不能声称严格复原历史披露金额。无需等 Snapshot。不要据此缩小主实验股票池，Rui 会在相同子样本上比较加入估值前后表现。

## C｜可先写 PCA 模块，收到 Rui 的统一输入后再跑正式实验

团队暂定月末收盘后打分，下个交易日收盘成交，持有至再下个月首个交易日收盘。最后一个完整信号为 2025-10。不要直接把底表的 ret_next_month 当成交易收益。

Rui 将提供统一模型表、13 列特征白名单、时间切分和训练入口。模型表含 `permno, signal_date, entry_date, exit_date, eligible, forward_return, target_rank, split` 及已按月横截面标准化的 13 列。只将白名单列送入 PCA。标签、交易结果、标识符和状态均不得作为特征。

- 初始训练 2006-01 至 2015-11，验证 2016-01 至 2019-11，测试 2020-01 至 2025-10。2015-12、2019-12 为边界隔离月。服从共享切分和年度扩展窗口，只用拟合时已实现标签的训练行。
- 每次拟合都仅在当期训练集上 fit PCA，取累计解释方差首次达到 90% 的最少主成分；同一窗口的后续数据只做 transform。无需重复标准化。复用 Rui 的模型、调参预算、验证指标和种子。
- M3 为 Ridge + PCA，M4 为 LightGBM + PCA。输出 `predictions_pca`，唯一键为 `model_id, signal_date, permno`，另含 `prediction, split, fit_date`。分数越高越看好。预测覆盖与对应原始模型一致，不能因未来无标签跳过打分。
- 一并提交 PCA 代码、每次拟合的训练截止日、主成分数量、各自及累计解释方差、载荷矩阵。由 Rui 统一执行 Top 50 等权回测和成本核算。

**回复 Xinshu 时**，先用几行说明 A 是否通过、文件位置、异常及需要 Rui 决定的事项。B、C 分别报告进度。未拿到 Rui 的模型表时，明确标注正式 PCA 实验待接入。
