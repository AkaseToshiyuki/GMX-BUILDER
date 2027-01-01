# GMXBUILDER 科学兼容性与能力边界

<p><a href="SCIENTIFIC_COMPATIBILITY.md">English</a> · <strong>简体中文</strong></p>

本文说明各工作流的力场组合、构建检查和验证范围。具体脂质与修饰的可用性以当前安装的能力注册表为准。

## 1. 查询当前能力

```bash
gmxbuilder list-ff
gmxbuilder list-water
gmxbuilder list-lipids
gmxbuilder lipid-library status
```

服务端对应的发现接口包括：

```text
GET /api/options
GET /api/patches?force_field=<name>
GET /api/crosslink-capabilities?force_field=<name>
GET /api/terminal-capabilities?force_field=<name>
GET /api/lipid-library-status?lipid_name=<name>&force_field=<name>&lipid_ff=<backend>
GET /api/coarse-grained/capabilities
```

选择力场后，界面会启用可用组合，禁用项和后端提示会列出备选方案。脂质库查询返回验收范围摘要（`metadata_scope` 为 `availability_summary`）。`checking` 表示正在检查。构建时程序会重新核对源数据，完整轨迹元数据保存在库文件中。

## 2. 力场家族

| 蛋白家族 | 膜 | 保留小分子 | 状态 |
|---|---|---|---|
| CHARMM36m / CHARMM36 | 已验证的 CHARMM36 脂质参数 | 精确/模块化 CHARMM 模板，或用户上传的匹配 CGenFF MOL2+STR | 逐分子身份、净电荷和 penalty 验证 |
| Amber14SB / Amber99SB / Amber99SB-ILDN | 逐脂质优先 Lipid21；缺失种类在混合模型验证后使用 GAFF2 | GAFF2 + AM1-BCC | GAFF2 小分子必须提供整数净电荷 |
| OPLS-AA | 仅精确安装的 OPLS 脂质后端 | 仅精确安装的 OPLS 参数 | 当前膜目录没有通用兼容后端 |

明确拒绝 CHARMM 蛋白与 GAFF 膜/配体、Amber 蛋白与 CHARMM/CGenFF 膜/配体，以及任何产生多个冲突 `[ defaults ]` 的组合。

在 Force Field 步骤选定力场和水模型后，Solvation 会沿用该组合。水模型策略 1.0 根据 `.itp` 文件和验证记录将组合分为 `recommended`、经回归测试的 `supported`、`expert-unvalidated` 和 `prohibited`。使用 `expert-unvalidated` 组合时，须通过 API 或 CLI 设置 `allow_unvalidated_water_model=true`。任务元数据会保留原有分类和确认记录。

## 3. 脂质与预平衡库

Amber 膜逐种脂质优先使用精确 Lipid21，缺失种类才分配 GAFF2。整膜 GAFF2 保留为显式选项。普通用户使用混合模型初始化前，GAFF2 客体必须已有在 90:10 Lipid21 POPC 宿主体系中采样、并由当前参数验证通过的构象；离线 V4 流程可生成这些证据。CHARMM36 与 CHARMM36m 保留不同的构象库身份。

Lipid21 的每个 1–4 对显式携带 LJ 系数、电荷及静电缩放（GROMACS pairs function 2），不依赖母力场的全局缩放。CHARMM plasmalogen 扩展只作用于分子内的烯醚局部结构；不能通过共享类型名称全局覆盖普通脂质的二面角。

严格库 schema 4 要求参数源文件、相关导出代码及采样宿主的内容指纹。缺少指纹或指纹变化的历史构象不再有效，也不能在修改后的参数下接续旧轨迹。1.0.50 随包提供 31 个已通过初始化检查的 V4 脂质与后端组合，共 123,720 个构象。具体组合和证据边界见[发布支持矩阵](release-support.zh-CN.md)。不兼容的历史资产仍不可用。

严格库条目只有同时满足下列条件才可运行时使用：

- 参数家族、schema、canonical molecular identity、拓扑/原子顺序签名及参数内容指纹匹配；
- 来自显式溶剂、半各向同性 NPT 工作流；
- 构象数量和元数据完整；
- APL、DHH、朝向和疏水核心质量门槛通过。

几何 bootstrap 构象不随软件发布，也不会被标记为预平衡库。某个拓扑存在但构象质量门槛失败时，该力场/脂质组合保持不可用，并显示其他通过验证的力场；程序不会用近似链长或同名分子替代。

界面按脂质和后端逐条显示验收范围。**初始化构象**通过构建准入。**预平衡构象**还须满足重复采样、平稳性、平台、重复间一致性及定量面积门槛。程序会对照底层采样记录核验 `ready` 和 `area_converged` 标记。

DAPG、DLIPG、DMPG、DOPG、DPPG、PAPG、POPG、SOPG 八种 PG 使用天然 R,S 模型。已有 Amber Lipid21 PG 模板由官方 **PGS** 头基模块的坐标和系数再生。CHARMM 磷脂酰肌醇模板匹配注册的质子位置：POP2/PAPI/SAPI 使用 P4 质子化的 PI(4,5)P2，SOP2 使用 P3 质子化的 PI(3,4)P2，净电荷均为 -4。LYSPG 按 [EC 2.3.2.3](https://enzyme.expasy.org/EC/2.3.2.3) 使用天然 PG 的 3′-O-L-赖氨酰取代并保留头基构型。TMCL/TOCL 的相同磷脂酰臂使中央甘油碳不具手性；立体完整性检查归一化等价阴离子磷酸共振表示，同时保留真正碳不对称性的检查。这些身份与参数检查只确定构建候选；每个候选仍须独立通过模拟证据和构建准入才能选择。

发布归档收录通过相应验收的组合。安装前会校验归档 SHA-256、严格库 schema，并逐条确认其中的构象库可由当前运行时加载。尚未完成或未通过生产质量门槛的组合不会进入归档，并在界面中保持不可用。

随版本提供的资产用以下命令校验和安装，具体条目数以命令输出为准：

```bash
gmxbuilder prebuilt-assets status
gmxbuilder prebuilt-assets install
gmxbuilder lipid-library status
```

管理员可使用 `gmxbuilder lipid-library status` 查看全局库状态。短时 `--test-mode` 结果只用于烟雾测试，不通过生产运行时质量门槛。

### 新脂质申请

网页不接受新脂质的提交、在线计算或重试。脂质选择器中的“Contact administrator”会提示从首页或公告板获取管理员邮箱，并在邮件中提供脂质名称、包含适用立体化学及形式电荷的 SMILES、所需力场。邮箱由维护者自行维护，不在构建器中硬编码。管理员审核、离线参数化并验证后再安排提供相应脂质。

已完成的历史任务私有脂质仍可读取和使用；未完成的旧计算不会在服务重启后自动恢复，任务会提示联系管理员或使用已安装脂质另建任务。

## 4. 小分子

- GAFF2 要求用户结合 pH、互变异构体、盐形式和配位状态，确认每个保留分子的整数净电荷。
- GAFF2 可以补氢，但生成结果不得改变输入重原子身份和顺序。
- CHARMM 默认使用[本地兼容后端](charmm_compat/README.md)，区分精确模板与需显式确认的研究域。
  CGenFF 导入是另一选项，需要上传针对同一化学结构的 MOL2 和 STR 输出；界面会
  分别说明文件用途。对于高 penalty 参数，请用外部量化计算验证，必要时重新拟合。
- 金属配位、共价配体、反应中间体及耦合质子化需要专门的参数化流程。

## 5. 核酸

标准线性 DNA/RNA 目前仅支持 Solvator 工作流，可选择以下两种力场：

| 力场 | DNA | RNA | 非共价小分子 |
|---|---|---|---|
| `charmm36m` | CHARMM36 | CHARMM36 | 本地 CHARMM 或匹配的 CGenFF MOL2+STR |
| `amber14sb_ol24` | OL24 | ff99bsc0+χOL3 | 自动 GAFF2 / AM1-BCC |

每条链按聚合物处理，使用对应力场的原生残基数据库生成 5′/3′ 羟基末端、氢原子、O3′–P 连接、键合项和积分链电荷。蛋白–DNA、蛋白–RNA 以及含有兼容非共价配体的复合物均可构建。该原生处理会将上传的核酸坐标替换为补全氢原子的 `pdb2gmx` 坐标；Step 3 Viewer 是继续流程前必须进行的坐标复核点。

`amber14sb_ol24` 在安装时下载、校验 SHA-256 并合并构成，不随代码直接分发；它在内置 ff14SB 上只补充核酸部分，要求 GROMACS 2026 或更高版本。未安装时不会显示为可用。非核酸的既有 ff14SB 参数保持一致；残基命名例外是 `RA` 在合并力场中表示 RNA 腺苷，不能再作为原 ff14SB 的镭离子名称。

断裂骨架、环状链、共价 DNA/RNA 杂合链及修饰或非标准核苷酸会明确阻断。膜内核酸及 Martini 核酸当前不可用。游离的核苷酸类配体仍进入小分子流程，不会被静默连接到核酸聚合物。

## 6. 蛋白质质子化、端基和修饰

PROPKA 根据单个静态结构建议离散质子化状态。请分别考虑膜电势、配体质子化、金属配位及多构象耦合，重点复核催化位点、埋藏氢键网络和辅因子。

游离蛋白端基使用 NH3+/COO− 模板。构建器根据模型 pKa（N 端 8.0、C 端 3.5）估算两端的带电比例。

- pH 4.45–7.05 时，两个带电态的占比均至少为 90%，构建继续。
- 在 pH 3.50–8.00 的其余区间，程序会报告实际占比并继续构建。
- 超出 pH 3.50–8.00 时，至少一个端基的带电态占比低于一半。当前仅提供带电游离端基模板，构建会停止。

请根据实验构建体选择游离端基或封端。真实含有 ACE/NME 的构建体需要目标力场提供完整模板，程序会将封端基团作为独立残基插入。缺少模板的选项保持禁用。

单残基修饰使用目标力场的原生模板。支持的修饰包括以下几类。

- Amber14SB 的单负/双负 Ser、Thr、Tyr 磷酸化；
- CHARMM36m 的磷酸化、若干 Lys/Arg/Cys 修饰、Tyr/Ser 修饰，以及明确构型的
  R-methionine sulfoxide、trans-(2S,4R)-hydroxyproline 和 hydroxylysine；
- Amber 蛋白家族的原生 hydroxyproline；
- 所有打包蛋白力场的 ASN/GLN 去酰胺化；
- Amber 蛋白家族的成对 CYS→CYX 二硫键模型，包括经过距离验证的跨链连接。

每个开放项必须满足：化学身份/电荷/立体构型唯一，原子增删和局部几何完整，RTP/HDB/bonded/non-bonded 参数齐全，checkpoint 后身份不变，并通过目标力场真实 `gmx grompp`。手性项还进行数值有向体积检查。

以下类别保持显式不可用：缺少完整参数的糖基化和长链脂化、化学名称冲突的 PCA/MLY/MYR 等近似模板、没有原生模板的单甲基 Arg/Cys 变体，以及尚未实现力场原生成对 patch 的 CHARMM 二硫键。相近名称或相似化学结构不能作为支持证据。

## 7. Martini 3 粗粒化边界

Martini 3 是独立分辨率和独立参数体系，不与上表的 Amber/CHARMM/OPLS 原子级分子拼接。首版使用固定的 Martini 3.0.0 资产、Martinize2/Vermouth 0.15.0 和 COBY 1.0.14。入口拆分为 Martini 3 Solvent 与 Martini 3 Bilayer：前者支持标准蛋白水相体系；后者支持指定每叶精确整数脂质数量的平面纯膜、混合/对称或非对称膜及可选标准蛋白。两者使用普通 W 水与 NA/CL，脂质权威列表由 capability API 返回。

膜体系具有独立 Orientation 步骤，采用与原子级膜流程一致的 PPM-like 能量/ 跨膜片段审查，并允许保存精确手动变换。周期盒根据确认后的分子包络、padding 和请求的膜尺寸自动推导，用户不需要输入可能截断定位蛋白的 Box Z。

折叠蛋白可使用 Elastic Network，单跨膜螺旋允许关闭，无序蛋白禁止使用通用网络。程序检查拓扑一致性、净电荷、盐浓度、双层朝向和几何范围。请在 Final Viewer 中根据蛋白的生物学拓扑确认膜内外朝向。

配体、PTM、糖链、核酸、任意自定义 CG 分子、混合分辨率、复杂曲面、Gō/OLIVES 及 backmapping 均不支持。输入审计会阻断，CG 构建使用独立参数。当前安装的权威脂质列表、后端版本和功能边界由 `GET /api/coarse-grained/capabilities` 返回，操作流程见 [用户手册](USER_MANUAL.zh-CN.md)。

## 8. 模拟前检查

导出前，构建器会检查输入、坐标检查点、拓扑、盒子、索引和 MDP 文件。

当前原子级拓扑未实现 HMR 或虚拟位点，因此受支持的成键约束下时间步长上限为 2 fs，未约束成键时上限为 1 fs。高级 MDP override 会在合并到最终文件之后再次校验，不能绕过时间步长、约束、CHARMM 非键参数、cutoff 或周期盒边界。最短周期盒高必须大于最大 `rlist/rvdw/rcoulomb` 的两倍；溶质到周期面的距离必须覆盖该最大 cutoff（周期膜只检查 Z）。初始速度使用由构建 seed 域分离派生的正整数 seed，并写入 MDP 和包内来源信息，不再输出隐式随机的 `gen-seed=-1`。

生产前至少应检查体系总电荷、膜 APL/厚度/上下叶朝向和空隙、蛋白朝向、溶剂层、离子位置、配体电荷/参数 penalty，并按包内脚本完成能量最小化和逐级平衡。建议对关键体系进行重复轨迹及独立实验/文献对照。

请针对研究目标选择观察量，检查独立重复之间的一致性和轨迹收敛情况。

## 9. 主要参考资料

- [GROMACS force-field overview](https://manual.gromacs.org/documentation/current/user-guide/force-fields.html)
- [GROMACS topology format and defaults](https://manual.gromacs.org/documentation/current/reference-manual/topologies/topology-file-formats.html)
- [Lipid21 validation](https://pubmed.ncbi.nlm.nih.gov/34286854/)
- [GAFF](https://pubmed.ncbi.nlm.nih.gov/15116359/)
- [CGenFF](https://pmc.ncbi.nlm.nih.gov/articles/PMC2888302/)
- [CHARMM36 lipid validation](https://pmc.ncbi.nlm.nih.gov/articles/PMC2922408/)
- [GROMACS pdb2gmx input databases](https://manual.gromacs.org/documentation/current/reference-manual/topologies/pdb2gmx-input-files.html)
- [RCSB Chemical Component Dictionary](https://www.rcsb.org/ligand)
- [Martini 3](https://doi.org/10.1038/s41592-021-01098-3)
- [Martini 3 tutorials](https://cgmartini.nl/docs/tutorials/Martini3/tutorials.html)


### 0.9.124 参数与诊断说明

CHARMM 的 PPCPL/PPEPL 采用 West 2020 原始 PLA18 参数，缩短乙烯醚脂链为 P-16:0；PPCPL 头基来自原生 POPC。0.9.124 修正了 C23/H3R/H3S 与 C33/H3X/H3Y 之间的电荷分配错误。旧版这两类 CHARMM 轨迹需要按修正参数重新构建，并核对各原子的电荷分配。原始文件地址、哈希与引用见英文版对应小节。

实验性 CHARMM 模型需要显式启用。请核对独立电荷样本的数量与分布。只有一个样本时，离散程度未知。线性模型的留出测试涵盖两个同系物。新骨架和物理观测量需要单独评估。

V4 分别报告局部构象准入、面积诊断和物相验证，沿用各条目记录的温度、POP2 精确批准及生产准入策略。离子报告同时给出请求浓度和包含中和离子的计数浓度。后者用初始可替换水分子数乘以 0.0299 nm³ 估算初始溶剂体积。

自动 GAFF 安装改用 AmberTools 24.8、ACPYPE 2023.10.27 与 Open Babel 3.1.1 的 Linux x86_64 完整工件锁；此前声明的 26.0 组合存在官方仓库依赖冲突。不会覆盖当前运行环境；未建立经核验锁文件的平台需使用另行验证的运行环境。
