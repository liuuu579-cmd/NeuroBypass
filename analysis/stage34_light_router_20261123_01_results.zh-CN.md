# Stage34 全文轻量路由与执行开销小试

仅使用 Stage33 的1536题训练集和384题校准集。此处为校准开发结果，不能作为泛化结论；未使用留出结果选择方案。

每项策略与同GPU的物理静态比较；计时3次，包含全文embedding、路由与真实执行。旧路由同时测bypass/compact以分离执行变化。

| 策略 | GPU | 实际类型 | 路径 | 准确率 | 秒数 | 相对静态耗时 | 平均剪层 |
|---|---:|---|---|---:|---:|---:|---:|
| prompt_s579_ref0_tol01_bypass | 0 | router | bypass | 63.02% | 49.950 | +1.00% | 12.188 |
| prompt_s579_ref0_tol01_compact | 0 | router | compact | 63.02% | 49.874 | +0.84% | 12.188 |
| prompt_s579_ref1_tol01_bypass | 0 | router | bypass | 56.77% | 42.898 | +0.38% | 16.781 |
| prompt_s579_ref1_tol01_compact | 0 | router | compact | 56.77% | 42.833 | +0.23% | 16.781 |
| static_K12 | 0 | static | physical | 63.80% | 49.456 | +0.00% | 12.000 |
| static_K16 | 0 | static | physical | 56.25% | 42.734 | +0.00% | 16.000 |
| static_K20 | 0 | static | physical | 50.78% | 36.061 | +0.00% | 20.000 |
| static_K24 | 0 | static | physical | 42.19% | 29.331 | +0.00% | 24.000 |
| light_bce_ref0_tol01 | 1 | router | compact | 63.54% | 48.471 | -2.35% | 12.948 |
| light_bce_ref1_tol01 | 1 | static | physical | 56.25% | 42.841 | -0.08% | 16.000 |
| light_pairwise_ref0_tol01 | 1 | router | compact | 63.02% | 49.635 | -0.00% | 12.250 |
| light_pairwise_ref1_tol01 | 1 | static | physical | 56.25% | 42.877 | +0.01% | 16.000 |
| static_K12 | 1 | static | physical | 63.80% | 49.635 | +0.00% | 12.000 |
| static_K16 | 1 | static | physical | 56.25% | 42.874 | +0.00% | 16.000 |
| static_K20 | 1 | static | physical | 50.78% | 36.086 | +0.00% | 20.000 |
| static_K24 | 1 | static | physical | 42.19% | 29.328 | +0.00% | 24.000 |

正的耗时变化表示更慢；静态回退如实标注。完整路由次数、峰值显存、重复计时方差和CPU资源记录保存在运行目录。

成本校准已加入训练提示词实测路由开销；候选模型执行时间仍来自训练集估计，最终结论以本次实测为准。

这是选择题评分，不是自由生成吞吐。动态模型权重常驻，未声称权重显存下降。
