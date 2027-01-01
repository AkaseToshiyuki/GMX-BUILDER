# GMXBUILDER 1.0.50 脂质支持范围

<p><a href="release-support.md">English</a> · <strong>简体中文</strong></p>

GMXBUILDER **1.0.50** 分发 **V4 脂质库**，含 31 个已准入的脂质/后端组合和 123,720 个构象。[机器可读矩阵](../src/gmxbuilder/data/prebuilt_assets/support-matrix.json) 逐项记录构象数量及验证范围。软件与资产分别版本化，安装和运行时均检查兼容性。

V4 是脂质库的版本。分发清单中的 `asset_version: 8` 是资产包的修订号。

## 已分发组合

| 后端 | 组合数 | 脂质 |
| --- | ---: | --- |
| Lipid21 / Amber14SB | 9 | DOPC, DOPE, DOPS, DPPC, DPPE, POPC, POPE, POPS, PSM |
| CHARMM36m | 11 | CHOL, DOPC, DOPE, DOPS, DPPC, DPPE, POPC, POPE, POPG, POPS, PSM |
| CHARMM36 | 11 | CHOL, DOPC, DOPE, DOPS, DPPC, DPPE, POPC, POPE, POPG, POPS, PSM |

表中按脂质和后端的组合计数。部分 CHARMM36 条目经参数等价性验证后复用 CHARMM36m 坐标，统计独立采样时同一条轨迹只计一次。混合膜中的每个组分都须与所选后端兼容。注册表共 336 个组合，本次收录 31 个，其余 305 个尚未收录。

本次分发沿用上版的坐标和参数缓存。当前检查排除了旧包中 6 个无法验证身份或参数兼容性的组合，包括 GAFF2 的 POP2、CHARMM36 的 POP3 和 POPI，以及 CHARMM36m 的 POP2、POP3 和 POPI。在线服务可以另行安装通过当前验收的库。

## 科学范围

31 个组合均通过**初始化构象**验收。每个条目的元数据记录分子身份、参数指纹、坐标和拓扑原子顺序、几何、来源、独立副本及局部构象检查。新体系需按目标组成和条件进行平衡。

归档另含 67 份 GAFF2/AM1-BCC 参数缓存，用于参数准备。装膜时，构建器会核对每种脂质的构象验收记录、分子身份、参数与协议。

## 安装与兼容性

通过安装器获取归档和单独分发的力场，再查看实际安装状态：

```bash
gmxbuilder prebuilt-assets status
gmxbuilder lipid-library status
```

资产清单固定归档大小及 SHA256。归档包含构象、证据元数据和 GAFF2 参数缓存，不包含单独下载的力场数据库。干净安装需要同时满足这些前提。升级保留较新的有效缓存；实际安装后的目录状态是可用性的依据。

读取器支持两种经验证的 CHARMM 安装布局：旧补充文件名和当前带 `gmxbuilder-` 前缀的文件名。仅固定内容哈希可识别为等价；系数变化、缺文件或新旧文件并存不能继承旧身份。已检查入口指令及 36 个保留 TPR 的完整拓扑/输入参数相等，原始证据指纹不变。

PSM 预处理例外仅适用于经审查的 128-PSM/TIP3P/等量 NaCl 体系和 GROMACS 2026.3 单精度版本。每个新体系都要单独执行预处理检查。

## 发布边界

本表列出全原子脂质的发布范围。Martini 3 的可用组分请查阅对应的能力列表。安装完成后，管理员可按需另行启动脂质模拟队列。
