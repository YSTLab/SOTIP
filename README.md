# SOTIP

## Microenvironment modeling with spatial omics data

Following organizational changes, we moved the SOTIP repository to [YSTLab](https://github.com/YSTLab) to simplify ongoing maintenance.

### Developers

Zhiyuan Yuan (zhiyuan AT fudan DOT edu DOT cn)\
Yisi Li (li-ys16 AT mails DOT tsinghua DOT edu DOT cn)

SOTIP uses spatial coordinates and molecular profiles to describe the neighborhood around each cell or spot. It compares neighborhoods by their cell composition and the similarity of the cell states they contain. SOTIP uses the resulting graph to quantify spatial heterogeneity (SHN), identify spatial domains (SDM) and compare microenvironments across samples (DME).

In the original study, SOTIP revealed a gradient in spatial heterogeneity across cortical layers and identified distinct tumor–immune microenvironments in triple-negative breast cancer.

![SOTIP workflow showing how spatial measurements and cell states form a microenvironment graph for three analyses](.github/sotip-workflow.png)

*Workflow from [Yuan et al. (2022), Fig. 1](https://www.nature.com/articles/s41467-022-34867-5/figures/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

## Tutorials

1. [Spatial heterogeneity in mouse cortex](https://sotip-docs.readthedocs.io/en/latest/tutorials/02_osmfish.html)
2. [Spatial domain identification in human cortex](https://sotip-docs.readthedocs.io/en/latest/tutorials/03_visium.html)
3. [Differential microenvironment analysis in liver fibrosis](https://sotip-docs.readthedocs.io/en/latest/tutorials/04_liver.html)

## Disclaimer

SOTIP is for research use only. It is not approved for clinical use.

SOTIP is not an official Tencent product.

## Copyright

SOTIP was originally developed at Tencent AI Lab.

Copyright © Tencent AI Lab. All rights reserved.

## References

Yuan, Z., Li, Y., Shi, M. et al. [SOTIP is a versatile method for microenvironment modeling with spatial omics data](https://doi.org/10.1038/s41467-022-34867-5). *Nature Communications* **13**, 7330 (2022).
