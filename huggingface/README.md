---
title: From-Scratch AI Agent
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
---

# From-Scratch AI Agent

A language model trained from scratch in pure numpy — no ML frameworks, no
external model APIs — wrapped in an agent that computes exact arithmetic,
searches the web when it needs to, and falls back to its own training corpus.

Model: 856K parameters, 3.4 MB, 512-token context, character-level
transformer with hand-derived backprop (gradient-checked).
