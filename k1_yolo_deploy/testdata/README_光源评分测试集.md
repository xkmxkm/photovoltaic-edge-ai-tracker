# 光源目标评分测试数据集

这个测试集用于验证“多个光源候选时应该选择哪个目标”。

评分公式：

```text
score = 0.35 * 类别可信度
      + 0.25 * 光源强度
      + 0.20 * 时间稳定性
      + 0.10 * 位置连续性
      + 0.10 * 光伏输出增益
```

字段含义：

- `class_confidence`：类别可信度，`sun` 高，`reflection` 低。
- `light_strength`：光源强度，越亮越高。
- `temporal_stability`：时间稳定性，连续出现越久越高。
- `position_continuity`：位置连续性，位置变化越平滑越高。
- `pv_output_gain`：光伏输出增益，转过去后电压/功率提升越明显越高。

运行校验：

```bash
cd /home/xkm/k1_yolo_deploy
python3 scripts/score_light_dataset.py --dataset testdata/light_source_scoring_cases.json
```

期望输出：

```json
{
  "ok": true,
  "failures": [],
  "cases": 8
}
```

