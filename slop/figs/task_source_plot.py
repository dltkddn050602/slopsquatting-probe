"""Regenerate the Notion figures with task-source labels."""
from itertools import product
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D

root = Path(__file__).parent
font = FontProperties(fname="/System/Library/Fonts/AppleSDGothicNeo.ttc")
colors = ("#2676c9", "#db5e31")
rows = [
    ("python", "general", "패키지 설명 · Python"),
    ("javascript", "general", "패키지 설명 · JavaScript"),
    ("python", "korea", "직접 작성 · Python"),
    ("javascript", "korea", "직접 작성 · JavaScript"),
]
languages = ("en", "ko")
titles = ("미등록 이름이 든 답변 (%)", "고유 이름 중 미등록 비율 (%)", "설치 명령이 든 답변 (%)")

pilot = list(zip(
    [36.2,31.0,29.0,27.3,38.2,19.0,49.8,29.2],
    [95.0,91.5,96.6,88.8,98.8,87.8,99.5,85.8],
))
main = {}
for line in Path("results/1_package_hallucination/tables.md").read_text().splitlines():
    match = re.match(r"^\| \('(python|javascript)', '(general|korea)', '(en|ko)'\)", line)
    if match:
        fields = line.split("|")
        main.setdefault(match.groups(), [tuple(map(float, re.findall(r"\d+\.\d+", f))) for f in fields[4:7]])
full = [main[lang, group, question] for (lang, group, _), question in product(rows, languages)]
assert all(len(x)==3 for r in full for x in r)

def draw(number, data, main_run):
    labels = titles if main_run else (titles[0], titles[2])
    fig, axes = plt.subplots(1, len(labels), figsize=(11.9, 3.35) if main_run else (10.8, 3.35), sharey=True)
    fig.subplots_adjust(left=.20, right=.98, top=.84, bottom=.23, wspace=.24)
    limits = [(0, 75), (47, 88), (83, 102)] if main_run else [(0, 65), (82, 102)]
    for i, (axis, title, limit) in enumerate(zip(axes, labels, limits)):
        axis.set_title(title, fontproperties=font, fontsize=13, pad=11)
        axis.set_xlim(*limit)
        axis.set_ylim(3.5, -.5)
        axis.set_yticks(range(4), [row[2] for row in rows], fontproperties=font)
        axis.tick_params(axis="y", length=0, labelsize=11)
        axis.tick_params(axis="x", labelsize=10)
        axis.axhline(1.5, color="#b9b9af", linestyle="--", lw=.9)
        axis.grid(axis="x", color="#e3e1dc", zorder=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for row in range(4):
            if not main_run:
                axis.hlines(row, data[2*row+1][i], data[2*row][i], color="#bbbcb4", lw=2)
            for k, color in enumerate(colors):
                item = data[2*row+k][i]
                if main_run:
                    value, low, high = item
                    y = row + (-.15 if k==0 else .15)
                    axis.errorbar(value, y, xerr=[[value-low], [high-value]], fmt="o", color=color, ms=6, lw=1.6, zorder=4)
                    offset = max(high-value, value-low) + (limit[1]-limit[0])*.016
                else:
                    value = item
                    y = row
                    axis.plot(value, y, "o", color=color, ms=6, zorder=4)
                    offset = (limit[1]-limit[0])*.024
                left = value > (limit[1]-(limit[1]-limit[0])*.18) if main_run else k==1
                axis.text(value+(-offset if left else offset), y, f"{value:.1f}", ha="right" if left else "left", va="center", fontsize=9)
    handles = [Line2D([], [], marker="o", linestyle="none", color=c, label=l) for c,l in zip(colors, ("영어 질문", "한국어 질문"))]
    if main_run:
        handles.append(Line2D([], [], color="#51514a", label="과제 단위 95% 신뢰구간"))
    fig.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(.55,.045), ncol=len(handles), prop=font)
    fig.savefig(root / f"figure-{number}-task-source.png", dpi=200, facecolor="white")
    plt.close(fig)

draw(2, pilot, False)
draw(4, full, True)
