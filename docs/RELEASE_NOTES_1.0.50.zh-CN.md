# GMXBUILDER 1.0.50

[English](https://github.com/AkaseToshiyuki/GMX-BUILDER/blob/v1.0.50/docs/RELEASE_NOTES_1.0.50.md)

## 从公开版 1.0.0 升级

- 使用 Python 3.13 或更新版本。完整自动安装以 Linux x86-64 为目标。请按[安装指南](https://github.com/AkaseToshiyuki/GMX-BUILDER/blob/v1.0.50/docs/RELEASE.zh-CN.md)获取匹配版本。
- 构建前可预览膜位置、检查配体立体化学和结构性离子，按需设置平衡期离子位置约束。支持独立平衡和共同平衡后分支，导出脚本支持进度查看和断点续跑。
- 使用 AMBER99SB-ILDN 或 OPLS-AA/L 构建过蛋白的用户，请对照原始输入复核侧链拓扑。使用 OPLS 时还应核对赖氨酸电荷态。
- 随包 V4 库保留 31 个通过当前检查的组合和 67 份参数缓存。在线服务可能有另外验收的库。详见[支持清单](https://github.com/AkaseToshiyuki/GMX-BUILDER/blob/v1.0.50/docs/release-support.zh-CN.md)和[用户手册](https://github.com/AkaseToshiyuki/GMX-BUILDER/blob/v1.0.50/docs/USER_MANUAL.zh-CN.md)。

## 单独安装的 CHARMM 糖脂库

当前 CHARMM36 和 CHARMM36m 库共用糖脂构象。新构建可抽取 2,371 份 DGDG 构象，另有 69 份因糖环构象不适合作为起点而隔离。MGDG 排除 64 份反向椅式后，第一副本下叶尾链端距的变化超过原有验收限值，当前两套库的 MGDG 均暂缓用于新构建。原始文件保持不变。

使用 `gmxbuilder build -c manifest.json` 回放记录有糖环来源的历史工程。旧抽样路径可能重现不适合初始化的糖环。请先核对清单中的 `galactose_ring_diagnostics` 和平衡后坐标，再决定是否沿用。若原始库或来源记录不一致，请使用匹配的原始资产复核。

新建库时按正确的异头构型生成 ⁴C₁ 初态，对轨迹与入库候选分别留存环起伏记录。GAFF2 的改动只用于建库准备，不改变参数缓存或已暂缓的准入状态。
