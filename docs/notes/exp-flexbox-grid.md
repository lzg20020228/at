---
title: '实验: Flexbox vs Grid 布局性能测试'
date: 2026-05-12
description: 比较 Flexbox 与 Grid 在大量元素下的渲染性能
tags: [CSS, 实验, 性能]
---

# 实验: Flexbox vs Grid 布局性能测试

- **日期**: 2026-05-12
- **目的**: 比较 Flexbox 与 Grid 在大量元素下的渲染性能
- **环境**: Chrome 125, Windows 11, i7-12700H
- **步骤**:
  1. 创建 1000 个子元素的容器
  2. 分别使用 Flexbox 和 Grid 布局
  3. 测量首次渲染时间和重排时间

## 结果

| 布局方式 | 首次渲染 | 重排时间 |
|---------|---------|---------|
| Flexbox | 45ms    | 12ms    |
| Grid    | 38ms    | 8ms     |

## 结论

Grid 在大量元素场景下性能略优，但差异不大。实际选择应根据布局需求决定。
