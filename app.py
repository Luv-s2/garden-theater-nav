import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle, Polygon
from matplotlib.path import Path as MplPath
import math
import heapq
from matplotlib import font_manager

# 日本語フォント：WindowsではYu Gothic/Meiryo等を優先し、LinuxではNoto CJKを利用
_available_fonts = {f.name for f in font_manager.fontManager.ttflist}
for _candidate in ["Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP", "Noto Sans JP"]:
    if _candidate in _available_fonts:
        plt.rcParams["font.family"] = _candidate
        break
plt.rcParams["axes.unicode_minus"] = False

# ==========================
# 座席データ
# ==========================

front_blocks = {
    "XA": {1:(10,20),2:(7,20),3:(4,20),4:(1,20),5:(1,20),6:(1,20),7:(1,20)},
    "XB": {1:(1,20),2:(1,20),3:(1,20),4:(1,20),5:(1,20),6:(1,20),7:(1,20)},
    "XC": {1:(1,11),2:(1,14),3:(1,17),4:(1,20),5:(1,20),6:(1,20),7:(1,20)}
}

center_blocks = {
    "A_left": {1:(5,8),2:(2,8),3:(2,8),4:(2,8),5:(2,8),6:(2,8),7:(2,8),8:(2,8),
               9:(1,8),10:(1,8),11:(1,8),12:(2,7)},
    "A_right": {1:(9,28),2:(9,28),3:(9,28),4:(9,28),5:(9,28),6:(9,28),7:(9,28),
                8:(9,28),9:(9,28),10:(9,28),11:(9,28),12:(9,28),13:(9,28),
                14:(9,28),15:(9,28),16:(11,28),17:(14,28),18:(17,28),
                19:(22,28),20:(27,28)},
    "B": {i:(1,20) for i in range(1,21)},
    "C_left": {1:(1,20),2:(1,20),3:(1,20),4:(1,20),5:(1,20),6:(1,20),7:(1,20),
               8:(1,20),9:(1,20),10:(1,20),11:(1,20),12:(1,20),13:(1,20),
               14:(1,20),15:(1,20),16:(1,18),17:(1,15),18:(1,12),19:(1,7),20:(1,2)},
    "C_right": {1:(21,24),2:(21,27),3:(21,27),4:(21,27),5:(21,27),6:(21,27),
                7:(21,27),8:(21,27),9:(21,28),10:(21,28),11:(21,28),12:(22,27)}
}

rear_blocks = {
    "D_left": {1:(2,13),2:(1,13),3:(1,13),4:(1,13),5:(1,13),6:(1,13),7:(2,13),
               8:(2,12),9:(2,10)},
    "D_right": {1:(20,31),2:(19,31),3:(18,31),4:(17,31),5:(16,31),6:(15,31),
                7:(14,31),8:(14,31),9:(14,31)},
    "E": {1:(1,18),2:(1,18),3:(1,18),4:(1,18),5:(1,18),6:(1,18),7:(1,18),
          8:(1,18),9:(1,18),10:(1,18),11:(1,17)},
    "F_left": {1:(1,12),2:(1,13),3:(1,14),4:(1,15),5:(1,16),6:(1,17),7:(1,18),
               8:(1,18),9:(1,18)},
    "F_right": {1:(19,30),2:(19,31),3:(19,31),4:(19,31),5:(19,31),6:(19,31),
                7:(19,30),8:(20,30),9:(22,30)}
}

# ==========================
# ブロックの色・ラベル定義
# ==========================

block_color = {
    "XA":"#ffb6c1","XB":"#ffb6c1","XC":"#ffb6c1",
    "A_left":"#87cefa","A_right":"#87cefa","B":"#eee8aa",
    "C_left":"#dda0dd","C_right":"#dda0dd",
    "D_left":"#ffdab9","D_right":"#ffdab9",
    "E":"#90ee90","F_left":"#8fbc8f","F_right":"#8fbc8f"
}

block_dict_map = {
    "XA":front_blocks,"XB":front_blocks,"XC":front_blocks,
    "A_left":center_blocks,"A_right":center_blocks,"B":center_blocks,
    "C_left":center_blocks,"C_right":center_blocks,
    "D_left":rear_blocks,"D_right":rear_blocks,"E":rear_blocks,
    "F_left":rear_blocks,"F_right":rear_blocks
}

block_label_map = {
    "XA": "XA", "XB": "XB", "XC": "XC",
    "A_left": "A", "A_right": "A", "B": "B",
    "C_left": "C", "C_right": "C",
    "D_left": "D", "D_right": "D",
    "E": "E",
    "F_left": "F", "F_right": "F"
}

# ==========================
# 座席の基本設定
# ==========================

SEAT_SCALE = 0.08
BLOCK_GAP = 1.2 + 5 * SEAT_SCALE
VERTICAL_GAP = 3 + 7 * SEAT_SCALE

block_position = {
    "XA": (0.8 * BLOCK_GAP, 0.2),
    "XB": (0, 0.2),
    "XC": (-0.8 * BLOCK_GAP, 0.2),

    "A_left": (2 * BLOCK_GAP, 0.6),
    "A_right": (0.8 * BLOCK_GAP, 0.6),
    "B": (0, 0.6),
    "C_left": (-0.8 * BLOCK_GAP, 0.6),
    "C_right": (-2.0 * BLOCK_GAP, 0.6),

    "D_left": (3.78, 1.6),
    "D_right": (2.4, 1.88),
    "E": (0, 1.7),
    "F_left": (-2.4, 1.88),
    "F_right": (-3.78, 1.6)
}

ROW_HEIGHT = 0.15

rotate_angle = {
    "A_left": -15,
    "C_right": 15,

    "D_left": 143.1,
    "D_right": 145,

    "F_left": -145,
    "F_right": -143.1,
}

# ==========================
# 座標計算 & 実ポリゴン頂点からの座標変換
# ==========================

def rotate_point(x, y, cx, cy, theta):
    rad = math.radians(theta)
    dx = x - cx
    dy = y - cy
    return (
        cx + dx * math.cos(rad) - dy * math.sin(rad),
        cy + dx * math.sin(rad) + dy * math.cos(rad)
    )


def _compute_slanted_polygons(block):
    """斜めブロックの各列のローカル座標ポリゴン頂点を生成"""
    rows = block_dict_map[block][block]
    sorted_rows = sorted(rows.keys())

    bx, by = block_position[block]
    y_center = by * VERTICAL_GAP
    polygons = []

    for row in sorted_rows:
        start, end = rows[row]
        seat_count = end - start + 1
        length = seat_count * SEAT_SCALE

        if block == "A_left":
            x_left = bx
        elif block == "C_right":
            x_left = bx - length
        else:
            x_left = bx + length / 2

        x0 = x_left
        y0 = y_center - ROW_HEIGHT / 2

        rect = [
            (x0, y0),
            (x0 + length, y0),
            (x0 + length, y0 + ROW_HEIGHT),
            (x0, y0 + ROW_HEIGHT)
        ]

        cx = x0 + length / 2
        cy = y_center

        theta = rotate_angle[block]
        if block == "C_right":
            theta = 12

        rect = [
            rotate_point(px, py, cx, cy, theta)
            for px, py in rect
        ]

        rect = [
            (round(px, 4), round(py, 4))
            for px, py in rect
        ]

        polygons.append((row, rect))

        ys = [p[1] for p in rect]
        y_center = max(ys) + 0.02

    return polygons


def _compute_row_polygon(block, row):
    """通常ブロックの1列分のローカル座標ポリゴン頂点を生成"""
    rows = block_dict_map[block][block]
    if row not in rows:
        return None

    bx, by = block_position[block]
    sorted_rows = sorted(rows.keys())
    local_index = sorted_rows.index(row)

    # D・Fの4ブロックは回転後に前方から後方へ列が並ぶよう列順を反転
    if block in ["D_left", "D_right", "F_left", "F_right"]:
        local_index = len(sorted_rows) - 1 - local_index

    y_center = by * VERTICAL_GAP + local_index * ROW_HEIGHT

    start, end = rows[row]
    seat_count = end - start + 1
    length = seat_count * SEAT_SCALE

    right_align = ["XA", "A_right"]
    left_align = ["XC", "C_left"]

    if block in right_align:
        x_left = bx
    elif block in left_align:
        x_left = bx - length
    else:
        x_left = bx - length / 2

    x0 = x_left
    y0 = y_center - ROW_HEIGHT / 2

    rect = [
        (x0, y0),
        (x0 + length, y0),
        (x0 + length, y0 + ROW_HEIGHT),
        (x0, y0 + ROW_HEIGHT)
    ]

    if block in rotate_angle and block not in ["A_left", "C_right"]:
        cx = bx
        cy = by * VERTICAL_GAP
        theta = rotate_angle[block]

        rect = [
            rotate_point(px, py, cx, cy, theta)
            for px, py in rect
        ]

    return rect


def _get_drawn_row_polygon(block, row):
    """描画関数が実際に使う、指定ブロック・列のローカル座標ポリゴンを返す"""
    if block in ["A_left", "C_right"]:
        return dict(_compute_slanted_polygons(block)).get(row)
    return _compute_row_polygon(block, row)


def get_seat_polygon_bounds():
    """実際に生成される全座席ポリゴンの頂点からバウンディングボックスを取得"""
    all_pts = []

    for block in ["A_left", "C_right"]:
        for _, rect in _compute_slanted_polygons(block):
            all_pts.extend(rect)

    regular_blocks = [
        "XA", "XB", "XC",
        "A_right", "B", "C_left",
        "D_left", "D_right", "E", "F_left", "F_right"
    ]
    for block in regular_blocks:
        for row in block_dict_map[block][block].keys():
            rect = _compute_row_polygon(block, row)
            if rect:
                all_pts.extend(rect)

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    return min(xs), max(xs), min(ys), max(ys)


# 実座席ポリゴン範囲からフロアマップ客席エリアへのアフィン変換パラメータを算出
_SEAT_MIN_X, _SEAT_MAX_X, _SEAT_MIN_Y, _SEAT_MAX_Y = get_seat_polygon_bounds()

_TARGET_X_MIN = 25.3
_TARGET_X_MAX = 71.0
_TARGET_Y_MIN = 23.3
_TARGET_Y_MAX = 69.0

_STAGE_H = 4.6
_STAGE_W = 27.0
_STAGE_TOP_GAP = 0.4
_STAGE_SEAT_GAP = 1.2
_STAGE_RESERVE_H = _STAGE_H + _STAGE_TOP_GAP + _STAGE_SEAT_GAP

_SIDE_PADDING = 1.6
_BOTTOM_PADDING = 1.5

_SRC_W = _SEAT_MAX_X - _SEAT_MIN_X
_SRC_H = _SEAT_MAX_Y - _SEAT_MIN_Y
_DST_W = (_TARGET_X_MAX - _TARGET_X_MIN) - 2 * _SIDE_PADDING
_DST_H = (_TARGET_Y_MAX - _TARGET_Y_MIN) - _STAGE_RESERVE_H - _BOTTOM_PADDING

_MAP_SCALE = min(_DST_W / _SRC_W, _DST_H / _SRC_H)
_SRC_CENTER_X = (_SEAT_MIN_X + _SEAT_MAX_X) / 2.0
_DST_CENTER_X = (_TARGET_X_MIN + _TARGET_X_MAX) / 2.0
_DST_SEAT_BOTTOM_Y = _TARGET_Y_MIN + _BOTTOM_PADDING


def to_floor_coords(x, y):
    """座席ローカル座標 (x, y) を2Fフロアマップ座標へ変換する"""
    fx = _DST_CENTER_X - (x - _SRC_CENTER_X) * _MAP_SCALE
    fy = _DST_SEAT_BOTTOM_Y + (_SEAT_MAX_Y - y) * _MAP_SCALE
    return fx, fy


def _get_block_center_floor_xy(block):
    """指定ブロックの全列ポリゴン頂点からフロアマップ上の中心座標を取得"""
    pts = []
    if block in ["A_left", "C_right"]:
        for _, rect in _compute_slanted_polygons(block):
            pts.extend([to_floor_coords(px, py) for px, py in rect])
    else:
        for row in block_dict_map[block][block].keys():
            rect = _compute_row_polygon(block, row)
            if rect:
                pts.extend([to_floor_coords(px, py) for px, py in rect])

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _get_row_center_floor_y(block, row):
    """指定ブロック・列のフロアマップ上の中心Y座標を取得"""
    rect = _compute_row_polygon(block, row)
    ys = [to_floor_coords(px, py)[1] for px, py in rect]
    return sum(ys) / len(ys)


def _get_gate_positions():
    """出入り口（AL4, AL3, AL2, AR3, AR2）のY座標を計算"""
    y_al4 = (_get_row_center_floor_y("A_right", 3) + _get_row_center_floor_y("A_right", 4)) / 2.0
    y_al3 = (_get_row_center_floor_y("A_right", 7) + _get_row_center_floor_y("A_right", 8)) / 2.0
    y_al2 = 41.3

    return {
        "AL4": y_al4,
        "AL3": y_al3,
        "AL2": y_al2,
        "AR3": y_al3,
        "AR2": y_al2,
    }


def get_selected_seat_floor_xy(block, row, seat):
    """描画済み列ポリゴンを基準に、指定席（左→右に増加）の中心座標を返す"""
    if block not in block_dict_map:
        return None
    rows = block_dict_map[block][block]
    if row not in rows:
        return None
    first, last = rows[row]
    if not (first <= seat <= last):
        return None

    rect = _get_drawn_row_polygon(block, row)
    if rect is None or len(rect) != 4:
        return None

    seat_count = last - first + 1
    seat_fraction = (seat - first + 0.5) / seat_count
    # D・Fは回転によりローカルX増加方向が画面右方向、他はX反転を考慮して逆向き
    if block in ["D_left", "D_right", "F_left", "F_right"]:
        t = seat_fraction
    else:
        t = 1.0 - seat_fraction

    top_x = rect[0][0] + t * (rect[1][0] - rect[0][0])
    top_y = rect[0][1] + t * (rect[1][1] - rect[0][1])
    bottom_x = rect[3][0] + t * (rect[2][0] - rect[3][0])
    bottom_y = rect[3][1] + t * (rect[2][1] - rect[3][1])

    local_x = (top_x + bottom_x) / 2.0
    local_y = (top_y + bottom_y) / 2.0
    return to_floor_coords(local_x, local_y)


# ==========================
# 2F 通路ネットワーク & 最短経路探索
# ==========================

def _row_floor_poly(block, row):
    rect = _get_drawn_row_polygon(block, row)
    return [to_floor_coords(px, py) for px, py in rect]


def _mid(p1, p2):
    return ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)


def _edge_mid_left(poly):
    """画面上で左側の辺の中点"""
    m03 = _mid(poly[0], poly[3])
    m12 = _mid(poly[1], poly[2])
    return m03 if m03[0] < m12[0] else m12


def _edge_mid_right(poly):
    """画面上で右側の辺の中点"""
    m03 = _mid(poly[0], poly[3])
    m12 = _mid(poly[1], poly[2])
    return m03 if m03[0] >= m12[0] else m12


def _edge_mid_top(poly):
    """画面上で上側（ステージ側）の辺の中点"""
    m01 = _mid(poly[0], poly[1])
    m23 = _mid(poly[2], poly[3])
    return m01 if m01[1] >= m23[1] else m23


def _edge_mid_bottom(poly):
    """画面上で下側（後方側）の辺の中点"""
    m01 = _mid(poly[0], poly[1])
    m23 = _mid(poly[2], poly[3])
    return m01 if m01[1] < m23[1] else m23


def _build_2f_corridor_network():
    """
    上下・左右に隣接する座席ポリゴンの「実際の隙間の中央」を幾何学的に計算し、
    ブロック・壁・設備に一切かぶらない通路ネットワークを構築する。
    """
    g_ys = _get_gate_positions()

    xa_r1, xa_r7 = _row_floor_poly("XA", 1), _row_floor_poly("XA", 7)
    xb_r1, xb_r7 = _row_floor_poly("XB", 1), _row_floor_poly("XB", 7)
    xc_r1, xc_r7 = _row_floor_poly("XC", 1), _row_floor_poly("XC", 7)

    al_r1, al_r12 = _row_floor_poly("A_left", 1), _row_floor_poly("A_left", 12)
    ar_r1, ar_r15, ar_r20 = _row_floor_poly("A_right", 1), _row_floor_poly("A_right", 15), _row_floor_poly("A_right", 20)
    b_r1, b_r20 = _row_floor_poly("B", 1), _row_floor_poly("B", 20)
    cl_r1, cl_r15, cl_r20 = _row_floor_poly("C_left", 1), _row_floor_poly("C_left", 15), _row_floor_poly("C_left", 20)
    cr_r1, cr_r12 = _row_floor_poly("C_right", 1), _row_floor_poly("C_right", 12)

    dl_r1, dl_r9 = _row_floor_poly("D_left", 1), _row_floor_poly("D_left", 9)
    dr_r1, dr_r9 = _row_floor_poly("D_right", 1), _row_floor_poly("D_right", 9)
    e_r1, e_r11 = _row_floor_poly("E", 1), _row_floor_poly("E", 11)
    fl_r1, fl_r9 = _row_floor_poly("F_left", 1), _row_floor_poly("F_left", 9)
    fr_r1, fr_r9 = _row_floor_poly("F_right", 1), _row_floor_poly("F_right", 9)

    y_front_mid = (_edge_mid_bottom(xb_r7)[1] + _edge_mid_top(b_r1)[1]) / 2.0

    x_xa_xb = (_edge_mid_right(xa_r7)[0] + _edge_mid_left(xb_r7)[0]) / 2.0
    x_xb_xc = (_edge_mid_right(xb_r7)[0] + _edge_mid_left(xc_r7)[0]) / 2.0
    x_ar_b = (_edge_mid_right(ar_r1)[0] + _edge_mid_left(b_r1)[0]) / 2.0
    x_b_cl = (_edge_mid_right(b_r1)[0] + _edge_mid_left(cl_r1)[0]) / 2.0

    x_al_ar_top = (_edge_mid_right(al_r1)[0] + _edge_mid_left(ar_r1)[0]) / 2.0
    x_al_ar_bot = (_edge_mid_right(al_r12)[0] + _edge_mid_left(ar_r15)[0]) / 2.0

    x_cl_cr_top = (_edge_mid_right(cl_r1)[0] + _edge_mid_left(cr_r1)[0]) / 2.0
    x_cl_cr_bot = (_edge_mid_right(cl_r15)[0] + _edge_mid_left(cr_r12)[0]) / 2.0

    p_dl_dr_top = _mid(_edge_mid_right(dl_r1), _edge_mid_left(dr_r1))
    p_dl_dr_bot = _mid(_edge_mid_right(dl_r9), _edge_mid_left(dr_r9))

    p_dr_e_top = _mid(_edge_mid_right(dr_r1), _edge_mid_left(e_r1))
    p_dr_e_bot = _mid(_edge_mid_right(dr_r9), _edge_mid_left(e_r11))

    p_e_fl_top = _mid(_edge_mid_right(e_r1), _edge_mid_left(fl_r1))
    p_e_fl_bot = _mid(_edge_mid_right(e_r11), _edge_mid_left(fl_r9))

    p_fl_fr_top = _mid(_edge_mid_right(fl_r1), _edge_mid_left(fr_r1))
    p_fl_fr_bot = _mid(_edge_mid_right(fl_r9), _edge_mid_left(fr_r9))

    y_mid_rear_center = (_edge_mid_bottom(b_r20)[1] + _edge_mid_top(e_r1)[1]) / 2.0

    p_mr_al_ar = (x_al_ar_bot, g_ys["AL2"])
    p_mr_dl_dr = (p_dl_dr_top[0] - 0.35, (_edge_mid_bottom(ar_r15)[1] + p_dl_dr_top[1]) / 2.0)
    p_mr_dr_e = (p_dr_e_top[0] - 0.25, (_edge_mid_bottom(ar_r20)[1] + p_dr_e_top[1]) / 2.0)
    p_mr_e_fl = (p_e_fl_top[0] + 0.25, (_edge_mid_bottom(cl_r20)[1] + p_e_fl_top[1]) / 2.0)
    p_mr_fl_fr = (p_fl_fr_top[0] + 0.35, (_edge_mid_bottom(cl_r15)[1] + p_fl_fr_top[1]) / 2.0)
    p_mr_cl_cr = (x_cl_cr_bot, g_ys["AR2"])

    x_left_hall = 23.0
    x_left_in = 26.1
    x_right_hall = 73.0
    x_right_in = 70.2

    nodes = {
        "ARENA_GATE": (79.0, 9.0),
        "ARENA_GATE_OUT": (79.0, 12.2),
        "ESC_2F": (66.0, 9.8),
        "ESC_2F_OUT": (64.5, 9.8),
        "ESC_2F_FOYER": (64.5, 14.0),

        "FOYER_HUB_R": (73.0, 14.0),
        "LOBBY_2F": (46.5, 14.0),
        "FOYER_HUB_L": (23.0, 14.0),

        "HALL_AL2": (x_left_hall, g_ys["AL2"]),
        "HALL_AL3": (x_left_hall, g_ys["AL3"]),
        "HALL_AL4": (x_left_hall, g_ys["AL4"]),
        "HALL_AR2": (x_right_hall, g_ys["AR2"]),
        "HALL_AR3": (x_right_hall, g_ys["AR3"]),

        "AL2": (25.0, g_ys["AL2"]),
        "AL3": (25.0, g_ys["AL3"]),
        "AL4": (25.0, g_ys["AL4"]),
        "AR2": (71.3, g_ys["AR2"]),
        "AR3": (71.3, g_ys["AR3"]),

        "L_IN_AL2": (x_left_in, g_ys["AL2"]),
        "L_IN_AL3": (x_left_in, g_ys["AL3"]),
        "L_IN_AL4": (x_left_in, g_ys["AL4"]),
        "L_IN_FM": (x_left_in, y_front_mid),
        "L_IN_XA1": (x_left_in, _edge_mid_left(xa_r1)[1]),

        "R_IN_AR2": (x_right_in, g_ys["AR2"]),
        "R_IN_AR3": (x_right_in, g_ys["AR3"]),
        "R_IN_FM": (x_right_in, y_front_mid),
        "R_IN_XC1": (x_right_in, _edge_mid_right(xc_r1)[1]),

        "FM_AL_AR": (x_al_ar_top, y_front_mid),
        "FM_XA_XB": (x_xa_xb, y_front_mid),
        "FM_AR_B": (x_ar_b, y_front_mid),
        "FM_B_CL": (x_b_cl, y_front_mid),
        "FM_XB_XC": (x_xb_xc, y_front_mid),
        "FM_CL_CR": (x_cl_cr_top, y_front_mid),

        "XA_XB_TOP": (x_xa_xb, _edge_mid_right(xa_r1)[1]),
        "XB_XC_TOP": (x_xb_xc, _edge_mid_right(xb_r1)[1]),

        "MR_AL_AR": p_mr_al_ar,
        "MR_DL_DR": p_mr_dl_dr,
        "MR_DR_E": p_mr_dr_e,
        "MR_AR_B": (x_ar_b, y_mid_rear_center),
        "MR_B_CL": (x_b_cl, y_mid_rear_center),
        "MR_E_FL": p_mr_e_fl,
        "MR_FL_FR": p_mr_fl_fr,
        "MR_CL_CR": p_mr_cl_cr,

        "DL_DR_TOP": p_dl_dr_top,
        "DL_DR_BOT": p_dl_dr_bot,
        "DR_E_TOP": p_dr_e_top,
        "DR_E_BOT": p_dr_e_bot,
        "E_FL_TOP": p_e_fl_top,
        "E_FL_BOT": p_e_fl_bot,
        "FL_FR_TOP": p_fl_fr_top,
        "FL_FR_BOT": p_fl_fr_bot,
    }

    edges = [
        ("ARENA_GATE", "ARENA_GATE_OUT"),
        ("ARENA_GATE_OUT", "FOYER_HUB_R"),
        ("ESC_2F", "ESC_2F_OUT"),
        ("ESC_2F_OUT", "ESC_2F_FOYER"),
        ("ESC_2F_FOYER", "FOYER_HUB_R"),
        ("ESC_2F_FOYER", "LOBBY_2F"),
        ("FOYER_HUB_R", "LOBBY_2F"),
        ("LOBBY_2F", "FOYER_HUB_L"),

        ("FOYER_HUB_L", "HALL_AL2"),
        ("HALL_AL2", "HALL_AL3"),
        ("HALL_AL3", "HALL_AL4"),
        ("FOYER_HUB_R", "HALL_AR2"),
        ("HALL_AR2", "HALL_AR3"),

        ("HALL_AL2", "AL2"),
        ("AL2", "L_IN_AL2"),
        ("HALL_AL3", "AL3"),
        ("AL3", "L_IN_AL3"),
        ("HALL_AL4", "AL4"),
        ("AL4", "L_IN_AL4"),

        ("HALL_AR2", "AR2"),
        ("AR2", "R_IN_AR2"),
        ("HALL_AR3", "AR3"),
        ("AR3", "R_IN_AR3"),

        ("L_IN_AL2", "L_IN_AL3"),
        ("L_IN_AL3", "L_IN_AL4"),
        ("L_IN_AL4", "L_IN_FM"),
        ("L_IN_FM", "L_IN_XA1"),

        ("R_IN_AR2", "R_IN_AR3"),
        ("R_IN_AR3", "R_IN_FM"),
        ("R_IN_FM", "R_IN_XC1"),

        ("L_IN_FM", "FM_AL_AR"),
        ("FM_AL_AR", "FM_XA_XB"),
        ("FM_XA_XB", "FM_AR_B"),
        ("FM_AR_B", "FM_B_CL"),
        ("FM_B_CL", "FM_XB_XC"),
        ("FM_XB_XC", "FM_CL_CR"),
        ("FM_CL_CR", "R_IN_FM"),

        ("FM_XA_XB", "XA_XB_TOP"),
        ("FM_XB_XC", "XB_XC_TOP"),

        ("FM_AL_AR", "MR_AL_AR"),
        ("FM_AR_B", "MR_AR_B"),
        ("FM_B_CL", "MR_B_CL"),
        ("FM_CL_CR", "MR_CL_CR"),

        ("L_IN_AL2", "MR_AL_AR"),
        ("MR_AL_AR", "MR_DL_DR"),
        ("MR_DL_DR", "MR_DR_E"),
        ("MR_DR_E", "MR_AR_B"),
        ("MR_AR_B", "MR_B_CL"),
        ("MR_B_CL", "MR_E_FL"),
        ("MR_E_FL", "MR_FL_FR"),
        ("MR_FL_FR", "MR_CL_CR"),
        ("MR_CL_CR", "R_IN_AR2"),

        ("MR_DL_DR", "DL_DR_TOP"),
        ("DL_DR_TOP", "DL_DR_BOT"),

        ("MR_DR_E", "DR_E_TOP"),
        ("DR_E_TOP", "DR_E_BOT"),

        ("MR_E_FL", "E_FL_TOP"),
        ("E_FL_TOP", "E_FL_BOT"),

        ("MR_FL_FR", "FL_FR_TOP"),
        ("FL_FR_TOP", "FL_FR_BOT"),
    ]

    return nodes, edges


_BLOCK_ALLOWED_EDGES = {
    "XA": [("L_IN_FM", "L_IN_XA1"), ("FM_XA_XB", "XA_XB_TOP")],
    "XB": [("FM_XA_XB", "XA_XB_TOP"), ("FM_XB_XC", "XB_XC_TOP")],
    "XC": [("FM_XB_XC", "XB_XC_TOP"), ("R_IN_FM", "R_IN_XC1")],
    "A_left": [("L_IN_AL2", "L_IN_AL3"), ("L_IN_AL3", "L_IN_AL4"), ("L_IN_AL4", "L_IN_FM"), ("FM_AL_AR", "MR_AL_AR")],
    "A_right": [("FM_AL_AR", "MR_AL_AR"), ("FM_AR_B", "MR_AR_B")],
    "B": [("FM_AR_B", "MR_AR_B"), ("FM_B_CL", "MR_B_CL")],
    "C_left": [("FM_B_CL", "MR_B_CL"), ("FM_CL_CR", "MR_CL_CR")],
    "C_right": [("FM_CL_CR", "MR_CL_CR"), ("R_IN_AR2", "R_IN_AR3"), ("R_IN_AR3", "R_IN_FM")],
    "D_left": [("L_IN_AL2", "MR_AL_AR"), ("MR_AL_AR", "MR_DL_DR"), ("DL_DR_TOP", "DL_DR_BOT")],
    "D_right": [("DL_DR_TOP", "DL_DR_BOT"), ("DR_E_TOP", "DR_E_BOT")],
    "E": [("DR_E_TOP", "DR_E_BOT"), ("E_FL_TOP", "E_FL_BOT")],
    "F_left": [("E_FL_TOP", "E_FL_BOT"), ("FL_FR_TOP", "FL_FR_BOT")],
    "F_right": [("FL_FR_TOP", "FL_FR_BOT"), ("MR_FL_FR", "MR_CL_CR"), ("MR_CL_CR", "R_IN_AR2")],
}

_ROUTE_SEAT_POLYGONS = None


def _get_route_seat_polygons():
    global _ROUTE_SEAT_POLYGONS
    if _ROUTE_SEAT_POLYGONS is None:
        _ROUTE_SEAT_POLYGONS = []
        for block, rows_data in block_dict_map.items():
            for row in rows_data[block]:
                poly = _get_drawn_row_polygon(block, row)
                if not poly:
                    continue
                fp = [to_floor_coords(x, y) for x, y in poly]
                xs, ys = [q[0] for q in fp], [q[1] for q in fp]
                _ROUTE_SEAT_POLYGONS.append((MplPath(fp), fp, min(xs), max(xs), min(ys), max(ys), block, row))
    return _ROUTE_SEAT_POLYGONS


def _segment_clears_seat_blocks(a, b, clearance=0.08, ignore_block=None, ignore_row=None):
    ax0, ay0 = a
    bx0, by0 = b
    min_x, max_x = min(ax0, bx0) - clearance, max(ax0, bx0) + clearance
    min_y, max_y = min(ay0, by0) - clearance, max(ay0, by0) + clearance
    candidates = [
        item for item in _get_route_seat_polygons()
        if not (item[3] < min_x or item[2] > max_x or item[5] < min_y or item[4] > max_y)
    ]
    length = math.hypot(bx0 - ax0, by0 - ay0)
    steps = max(4, int(length / 0.08))

    def point_segment_distance(px, py, x1, y1, x2, y2):
        dx, dy = x2 - x1, y2 - y1
        den = dx * dx + dy * dy
        if den == 0:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / den))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    for i in range(steps + 1):
        t = i / steps
        px, py = ax0 + t * (bx0 - ax0), ay0 + t * (by0 - ay0)
        for item in candidates:
            path, poly = item[0], item[1]
            is_target_row = (item[6] == ignore_block and item[7] == ignore_row)
            if path.contains_point((px, py)) and not (is_target_row and t >= 0.85):
                return False
            if is_target_row:
                continue
            for j in range(len(poly)):
                x1, y1 = poly[j]
                x2, y2 = poly[(j + 1) % len(poly)]
                if point_segment_distance(px, py, x1, y1, x2, y2) < clearance:
                    return False
    return True


def _project_point_to_segment(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    den = dx * dx + dy * dy
    if den == 0:
        return a
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / den))
    return (a[0] + t * dx, a[1] + t * dy)


def _dijkstra_path(nodes, edges, start_node, goal_node):
    graph = {n: [] for n in nodes}
    for u, v in edges:
        if u in nodes and v in nodes:
            d = math.hypot(nodes[v][0] - nodes[u][0], nodes[v][1] - nodes[u][1])
            graph[u].append((v, d))
            graph[v].append((u, d))

    pq = [(0.0, start_node)]
    dist = {start_node: 0.0}
    prev = {}
    while pq:
        cost, u = heapq.heappop(pq)
        if cost != dist.get(u):
            continue
        if u == goal_node:
            path = [u]
            while u in prev:
                u = prev[u]
                path.append(u)
            path.reverse()
            return path
        for v, w in graph.get(u, []):
            nc = cost + w
            if nc < dist.get(v, float("inf")):
                dist[v] = nc
                prev[v] = u
                heapq.heappush(pq, (nc, v))
    return None


def _path_length(points):
    return sum(
        math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
        for i in range(len(points) - 1)
    )


def _compact_path_points(pts):
    compact = []
    for pt in pts:
        if compact and math.hypot(pt[0] - compact[-1][0], pt[1] - compact[-1][1]) < 0.04:
            continue
        compact.append(pt)
        while len(compact) >= 3:
            p0, p1, p2 = compact[-3:]
            cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
            if abs(cross) < 1e-4:
                compact.pop(-2)
            else:
                break
    return compact


def get_2f_route_info(start_point, block, row, seat):
    """
    出発地点から指定座席までの2F移動ルートを計算して返す。
    ・出入り口（AL4, AL3, AL2, AR3, AR2）が出発地点の場合：その出入り口から座席までの最短経路。
    ・それ以外（アリーナゲート、2F〜5Fロビー）が出発地点の場合：
      目的の座席に一番近い出入り口（扉）を優先選択し、ホワイエ経由でその出入り口から入る経路。
    """
    if block not in _BLOCK_ALLOWED_EDGES:
        return None
    seat_xy = get_selected_seat_floor_xy(block, row, seat)
    if seat_xy is None:
        return None

    poly = _get_drawn_row_polygon(block, row)
    if not poly:
        return None
    fp = [to_floor_coords(px, py) for px, py in poly]
    side_left = _mid(fp[0], fp[3])
    side_right = _mid(fp[1], fp[2])
    sides = sorted([side_left, side_right], key=lambda q: math.hypot(seat_xy[0] - q[0], seat_xy[1] - q[1]))

    gate_names = ("AL4", "AL3", "AL2", "AR3", "AR2")
    start_node_map = {
        "AL4": "AL4",
        "AL3": "AL3",
        "AL2": "AL2",
        "AR3": "AR3",
        "AR2": "AR2",
        "アリーナゲート": "ARENA_GATE",
        "2Fロビー": "LOBBY_2F",
        "3Fロビー": "ESC_2F",
        "4Fロビー": "ESC_2F",
        "5Fロビー": "ESC_2F",
    }
    start_node = start_node_map.get(start_point)
    if not start_node:
        return None

    base_nodes, base_edges = _build_2f_corridor_network()
    allowed_edges = _BLOCK_ALLOWED_EDGES[block]

    valid_entries = []
    for side_idx, side_pt in enumerate(sides):
        for ei, (u, v) in enumerate(allowed_edges):
            pu, pv = base_nodes[u], base_nodes[v]
            proj = _project_point_to_segment(side_pt, pu, pv)
            if _segment_clears_seat_blocks(proj, side_pt, clearance=0.06, ignore_block=block, ignore_row=row):
                valid_entries.append((side_idx, ei, side_pt, u, v, proj))
        if valid_entries:
            break

    if not valid_entries:
        return None

    if start_point in gate_names:
        best = None
        for side_idx, ei, side_pt, u, v, proj in valid_entries:
            nodes = dict(base_nodes)
            edges = list(base_edges)
            entry_node = f"_ROW_ENTRY_{side_idx}_{ei}"
            nodes[entry_node] = proj
            edges.append((u, entry_node))
            edges.append((entry_node, v))

            node_path = _dijkstra_path(nodes, edges, start_node, entry_node)
            if not node_path:
                continue
            compact = _compact_path_points([nodes[n] for n in node_path] + [side_pt, seat_xy])
            score = _path_length(compact) + side_idx * 0.5
            if best is None or score < best[0]:
                best = (score, compact, start_point)

        if best is None:
            return None
        return {"points": best[1], "gate": best[2]}

    best_gate_choice = None
    for g in gate_names:
        for side_idx, ei, side_pt, u, v, proj in valid_entries:
            nodes = dict(base_nodes)
            edges = list(base_edges)
            entry_node = f"_ROW_ENTRY_{side_idx}_{ei}"
            nodes[entry_node] = proj
            edges.append((u, entry_node))
            edges.append((entry_node, v))

            g_to_seat_nodes = _dijkstra_path(nodes, edges, g, entry_node)
            if not g_to_seat_nodes:
                continue
            g_to_seat_pts = _compact_path_points([nodes[n] for n in g_to_seat_nodes] + [side_pt, seat_xy])
            seat_dist = _path_length(g_to_seat_pts)

            start_to_g_nodes = _dijkstra_path(base_nodes, base_edges, start_node, f"HALL_{g}")
            if not start_to_g_nodes:
                continue

            outer_pts = [base_nodes[n] for n in start_to_g_nodes]
            outer_dist = _path_length(outer_pts)
            score = (round(seat_dist, 2), side_idx, outer_dist)

            if best_gate_choice is None or score < best_gate_choice[0]:
                full_pts = _compact_path_points(outer_pts + g_to_seat_pts)
                best_gate_choice = (score, full_pts, g)

    if best_gate_choice is None:
        return None
    return {"points": best_gate_choice[1], "gate": best_gate_choice[2]}


# ==========================
# 2Fフロアマップ背景の描画
# ==========================

def draw_2f_floormap_base(fig, ax):
    bg = "#efefef"
    wall = "#9f9f9f"

    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    ax.add_patch(Rectangle((0, 88),100,12,facecolor=wall,edgecolor="none"))
    ax.add_patch(Rectangle((0, 85),13,3,facecolor=wall,edgecolor="none"))
    ax.add_patch(Polygon([(10, 25),(8, 81),(24, 81),(24, 25)],closed=True,facecolor=wall,edgecolor="none"))
    ax.add_patch(Rectangle((24, 65),60,16,facecolor=wall,edgecolor="none"))
    ax.add_patch(Rectangle((75, 36),9,40,facecolor=wall,edgecolor="none"))
    ax.add_patch(Rectangle((84, 0),16,100,facecolor=wall,edgecolor="none"))
    ax.add_patch(Rectangle((84,0),22,100,facecolor=wall,edgecolor="none"))

    ax.add_patch(Rectangle((13, 81),86,10,facecolor=bg,edgecolor="none"))

    seat = Rectangle((25, 22),47,47,facecolor="white",edgecolor="#c4c4c4",linewidth=2)
    ax.add_patch(seat)

    ax.add_patch(Rectangle((21, 22),4,47,facecolor=bg,edgecolor="none"))
    ax.add_patch(Rectangle((71, 22),4,47,facecolor=bg,edgecolor="none"))

    foyer = Rectangle((17, 5),64,18,facecolor=bg,edgecolor="none")
    ax.add_patch(foyer)
    ax.text(46.5,14,"ホワイエ",ha="center",fontsize=12)

    shop = Rectangle((10, 5),12,16,facecolor="#bcd7b2",edgecolor="#999999")
    ax.add_patch(shop)
    ax.text(16,13,"売店",ha="center",va="center",fontsize=10)
    ax.add_patch(Rectangle((10, 5),0.3,25,facecolor=wall,edgecolor="none"))

    ax.add_patch(Rectangle((13.5, 24),3,4,facecolor="white",edgecolor="gray"))
    ax.text(15,26,"EV",ha="center",va="center",fontsize=8)

    ax.add_patch(Rectangle((84, 20),8.5,15,facecolor="#d7edf6",edgecolor="none"))
    ax.text(88.25, 27.5, "WC", fontsize=8, ha="center", va="center")
    ax.add_patch(Rectangle((84, 5),8.5,15,facecolor="#f1dbe4",edgecolor="none"))
    ax.text(88.25, 12.5, "WC", fontsize=8, ha="center", va="center")
    ax.add_patch(Rectangle((84, 5),0.3,30,facecolor=wall,edgecolor="none"))
    ax.add_patch(Rectangle((84, 20),10,0.3,facecolor=wall,edgecolor="none"))

    ax.add_patch(Rectangle((75, 50),5,3,facecolor="#f4d46d",edgecolor="#999"))
    ax.text(77.6,50.5,"自販機",fontsize=8,ha="center")

    ax.add_patch(Rectangle((75, 45),5,4,facecolor="#d9d9d9",edgecolor="#999"))
    ax.text(77.8,46.5,"喫煙",fontsize=8,ha="center")

    ax.add_patch(Rectangle((77, 36),4,5,facecolor="white",edgecolor="gray"))
    ax.text(79,38.5,"EV",ha="center",va="center",fontsize=8)

    ax.add_patch(Rectangle((25,23),0.3,46,facecolor="#c4c4c4",edgecolor="none"))
    ax.add_patch(Rectangle((71,23),0.3,46,facecolor="#c4c4c4",edgecolor="none"))
    ax.add_patch(Rectangle((71,55),5,20,facecolor=wall,edgecolor="none"))
    ax.add_patch(Rectangle((25,23),46,0.3,facecolor="#c4c4c4",edgecolor="none"))

    ax.text(79,8,"アリーナ\nゲート",ha="center",va="center",fontsize=10)
    gate = Rectangle((74, 5),10,6,facecolor=bg,edgecolor="#999999",linewidth=1)
    ax.add_patch(gate)
    ax.add_patch(Rectangle((10, 5),88,0.3,facecolor=wall,edgecolor="none"))

    # 出入り口（扉開口＋矢印＋ラベル）
    gate_ys = _get_gate_positions()

    for name in ("AL4", "AL3", "AL2"):
        gy = gate_ys[name]
        ax.add_patch(Rectangle((24.8, gy - 0.8), 0.7, 1.6, facecolor="white", edgecolor="#999999", linewidth=0.6, zorder=6))
        ax.plot([24.4, 25.6], [gy, gy], color="#555555", linewidth=1.1, zorder=7)
        ax.text(25.7, gy, "▶", fontsize=5.5, color="#555555", ha="left", va="center", zorder=8)
        ax.text(24.1, gy, name, fontsize=9, fontweight="bold", ha="right", va="center", zorder=8)

    for name in ("AR3", "AR2"):
        gy = gate_ys[name]
        ax.add_patch(Rectangle((70.8, gy - 0.8), 0.7, 1.6, facecolor="white", edgecolor="#999999", linewidth=0.6, zorder=6))
        ax.plot([70.7, 71.9], [gy, gy], color="#555555", linewidth=1.1, zorder=7)
        ax.text(70.6, gy, "◀", fontsize=5.5, color="#555555", ha="right", va="center", zorder=8)
        ax.text(72.2, gy, name, fontsize=9, fontweight="bold", ha="left", va="center", zorder=8)

    ax.add_patch(Rectangle((66,9.5),8,1.5,facecolor="#dddddd",edgecolor="gray"))
    ax.add_patch(Rectangle((66,8),8,1.5,facecolor="#dddddd",edgecolor="gray"))
    ax.text(70,9,"ESC",ha="center",fontsize=8)

    ax.add_patch(Rectangle((66,5),8,3,facecolor="#dddddd",edgecolor="gray"))
    ax.text(70,6,"階段",ha="center",fontsize=8)


# ==========================
# 客席エリア内の壁とステージ描画
# ==========================

def draw_seating_inner_walls_and_stage(ax):
    wall_color = "#9f9f9f"
    wall_width = 1.8

    left_wall_x = 4.45
    right_wall_x = -4.45
    slope_start_y = 5.45
    back_y = 7.72
    back_left_x = 1.5
    back_right_x = -1.5

    bl_top = (25.15, to_floor_coords(left_wall_x, slope_start_y)[1])
    bl_bot = to_floor_coords(back_left_x, back_y)
    ax.plot([bl_top[0], bl_bot[0]], [bl_top[1], bl_bot[1]], color=wall_color, linewidth=wall_width, zorder=4)

    br_top = (71.0, to_floor_coords(right_wall_x, slope_start_y)[1])
    br_bot = to_floor_coords(back_right_x, back_y)
    ax.plot([br_top[0], br_bot[0]], [br_top[1], br_bot[1]], color=wall_color, linewidth=wall_width, zorder=4)

    ax.plot([bl_bot[0], br_bot[0]], [bl_bot[1], br_bot[1]], color=wall_color, linewidth=wall_width, zorder=4)

    stage_y0 = _TARGET_Y_MAX - _STAGE_TOP_GAP - _STAGE_H
    stage_x0 = _DST_CENTER_X - _STAGE_W / 2.0

    stage = patches.Rectangle(
        (stage_x0, stage_y0),
        _STAGE_W,
        _STAGE_H,
        linewidth=1.5,
        edgecolor="#333333",
        facecolor="#555555",
        zorder=4
    )
    ax.add_patch(stage)

    ax.text(
        _DST_CENTER_X,
        stage_y0 + _STAGE_H / 2.0,
        "STAGE",
        fontsize=12,
        color="white",
        ha="center",
        va="center",
        fontweight="bold",
        zorder=6
    )


# ==========================
# ブロック・ラベル描画
# ==========================

def draw_slanted_block(ax, block, highlight_row=None):
    for row, rect in _compute_slanted_polygons(block):
        transformed_rect = [to_floor_coords(px, py) for px, py in rect]

        poly = patches.Polygon(
            transformed_rect,
            closed=True,
            linewidth=0.7,
            edgecolor="#666666",
            facecolor="#ff6666" if row == highlight_row else block_color[block],
            antialiased=True,
            alpha=0.9,
            zorder=5
        )
        ax.add_patch(poly)


def draw_row_rect(ax, block, row, highlight=False):
    rect = _compute_row_polygon(block, row)
    if rect is None:
        return

    transformed_rect = [to_floor_coords(px, py) for px, py in rect]
    color = "#ff6666" if highlight else block_color[block]

    poly = patches.Polygon(
        transformed_rect,
        closed=True,
        linewidth=0.5,
        edgecolor="#666666",
        facecolor=color,
        alpha=0.9,
        zorder=5
    )
    ax.add_patch(poly)


def draw_block_labels(ax):
    all_blocks = [
        "XA", "XB", "XC",
        "A_left", "A_right", "B", "C_left", "C_right",
        "D_left", "D_right", "E", "F_left", "F_right"
    ]
    for block in all_blocks:
        cx, cy = _get_block_center_floor_xy(block)
        label = block_label_map[block]
        fontsize = 7.5 if block in ["A_left", "C_right"] else 9.0
        ax.text(
            cx,
            cy,
            label,
            fontsize=fontsize,
            color="black",
            fontweight="bold",
            ha="center",
            va="center",
            zorder=15
        )


# ==========================
# 2F 統合マップ描画
# ==========================

def draw_map(highlight_block=None, highlight_row=None, highlight_seat=None, route_points=None):

    fig, ax = plt.subplots(figsize=(12, 8))

    draw_2f_floormap_base(fig, ax)
    draw_seating_inner_walls_and_stage(ax)

    draw_slanted_block(
        ax,
        "A_left",
        highlight_row if highlight_block == "A_left" else None
    )
    draw_slanted_block(
        ax,
        "C_right",
        highlight_row if highlight_block == "C_right" else None
    )

    draw_order = [
        "XA", "XB", "XC",
        "A_right", "B", "C_left",
        "D_left", "D_right", "E", "F_left", "F_right"
    ]

    for block in draw_order:
        rows = block_dict_map[block][block]
        for row in rows.keys():
            hl = (block == highlight_block and row == highlight_row)
            draw_row_rect(ax, block, row, highlight=hl)

    draw_block_labels(ax)

    if route_points and len(route_points) >= 2:
        rx, ry = zip(*route_points)
        ax.plot(
            rx, ry,
            color="#2563eb",
            linewidth=2.8,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=25
        )
        ax.scatter([rx[0]], [ry[0]], s=70, color="#16a34a", edgecolors="white", linewidths=1.2, zorder=28)

    if highlight_block is not None and highlight_row is not None and highlight_seat is not None:
        seat_xy = get_selected_seat_floor_xy(highlight_block, highlight_row, highlight_seat)
        if seat_xy is not None:
            ax.scatter([seat_xy[0]], [seat_xy[1]], s=80, color="#111827", edgecolors="white", linewidths=1.3, zorder=30)

    ax.set_xlim(0, 120)
    ax.set_ylim(-10, 100)

    ax.set_aspect("equal")
    ax.axis("off")

    plt.tight_layout()

    return fig


# ==========================
# 3〜5階 座席データ
# ==========================

GALLERY_RAW = {
    "3階": {
        "1A_front": "7-13,6-13,5-13,4-13,3-13,1-13",
        "1A_back": "1-10,2-10,8-10",
        "1B_f": "1-13,1-14,1-15,1-16,1-17,1-17,1-18",
        "1B_b": "1-20,3-20,5-20,7-20,8-12",
        "1C_f": "1-15,1-15,1-15,1-16,1-16,1-15,1-16",
        "1C_b": "1-16,1-16,1-17,1-17",
        "1D_f": "1-13,1-14,1-15,1-14,1-15,1-16,1-16",
        "1D_b": "1-16,1-17,1-17,1-18,1-18,1-6",
        "1E_f": "1-18,1-19,1-20,1-19,1-20,1-20",
        "1E_b": "1-17,1-16,1-17,1-18",
        "1F_f": "1-13,1-14,1-15,1-14,1-15,1-16,1-16",
        "1F_b": "1-16,1-17,1-17,1-18,1-18,13-18",
        "1G_f": "1-15,1-15,1-15,1-16,1-16,1-15,1-16",
        "1G_b": "1-16,1-16,1-17,1-17",
        "1H_f": "1-13,1-14,1-15,1-16,1-17,1-17,1-18",
        "1H_b": "1-20,1-18,1-16,1-14,9-13",
        "1I_f": "1-7,1-8,1-9,1-10,1-11,1-13",
        "1I_b": "1-7,1-8,1-2",
    },
    "4階": {
        "2A": "3-13,3-13,1-13,3-13,6-13,9-13",
        "2B_f": "3-19,2-19,2-19,1-19,2-19,2-19,4-19",
        "2B_b": "1-8,2-8,3-8,4-8,4-8",
        "2C_f": "1-16,1-16,1-16,1-16,1-17,1-17,1-17",
        "2C_b": "1-17,1-17,1-19,1-19,1-19,1-19",
        "2D_f": "1-18,1-18,1-19,1-19,1-19,1-19",
        "2D_b": "1-16,1-17,1-18,1-18,1-19,1-18,1-19,1-20,1-19",
        "2E_f": "1-18,1-17,1-18,1-19",
        "2E_b": "1-18,1-19,1-20,1-19,1-20,1-19,1-20,1-19,1-19,2-18",
        "2F_f": "1-18,1-18,1-19,1-19,1-19",
        "2F_b": "1-16,1-17,1-18,1-18,1-19,1-18,1-19,1-20,1-19",
        "2G_f": "1-16,1-16,1-16,1-16,1-17,1-17,1-17",
        "2G_b": "1-17,1-17,1-19,1-19,1-19,1-19",
        "2H_f": "1-17,1-18,1-18,1-19,1-18,1-18,1-16",
        "2H_b": "1-8,1-7,1-6,1-5,1-5",
        "2I": "1-11,1-11,1-13,1-11,1-8,1-5",
    },
    "5階": {
        "3A": "1-10,1-10,1-10,3-10,5-10,8-10",
        "3B": "1-17,2-17,3-17,4-17,5-17,7-18,8-18,10-16",
        "3C_f": "1-17,1-17,1-17,1-18,1-17,1-17",
        "3C_b": "1-19,1-19,1-19,1-19,1-20,1-20,3-20,6-20",
        "3D_f": "1-18,1-19,1-19,1-19,1-20",
        "3D_b": "1-20,1-20,1-20,1-20,1-20,1-20,2-20,3-19",
        "3E_f": "1-18,1-19,1-20,1-20",
        "3E_b": "1-20,1-20,1-20,1-20,1-20,1-20,1-20",
        "3F_f": "1-18,1-19,1-19,1-19,1-20",
        "3F_b": "1-20,1-20,1-20,1-20,1-20,1-20,2-20,2-18",
        "3G_f": "1-17,1-17,1-17,1-18,1-17,1-17",
        "3G_b": "1-19,1-19,1-19,1-19,1-20,1-20,1-18,1-15",
        "3H": "1-17,1-16,1-15,1-14,1-13,1-12,1-11,2-8",
        "3I": "1-10,1-10,1-10,1-8,1-6,1-3",
    },
}

def parse_gallery_data():
    parsed = {}
    for floor, raw_blocks in GALLERY_RAW.items():
        parsed[floor] = {}
        for key, raw_rows in raw_blocks.items():
            parsed[floor].setdefault(key.split('_')[0], [])
            ranges = []
            for token in raw_rows.split(','):
                token = token.strip()
                if not token:
                    continue
                a, b = [int(v) for v in token.split('-')]
                if a > b:
                    raise ValueError(f"座席番号の範囲が逆です: {floor} {key} {token}")
                ranges.append((a, b))
            parsed[floor][key.split('_')[0]].extend(ranges)
    return parsed

GALLERY_SEATS = parse_gallery_data()

# 3階の左右対称配置
GALLERY_LAYOUT_3F = {
    "A": (-3.57, -1.05,  35),
    "B": (-3.54,  0.85,  45),
    "C": (-2.97,  2.83,  35),
    "D": (-1.515, 4.05,  15),
    "E": ( 0.00,  4.29,    0),
    "F": ( 1.515, 4.05, -15),
    "G": ( 2.97,  2.83, -35),
    "H": ( 3.54,  0.85, -45),
    "I": ( 3.57, -1.05, -35),
}

GALLERY_LAYOUT_OTHER = {
    "A": (-2.45, -4.05, 0), "B": (0.0, -4.05, 0), "C": (2.45, -4.05, 0),
    "D": (-2.45, -1.35, 0), "E": (0.0, -1.35, 0), "F": (2.45, -1.35, 0),
    "G": (-2.55, 2.15, 45), "H": (0.0, 3.55, 0), "I": (2.55, 2.15, -45),
}
GALLERY_COLORS = {
    "A":"#f7b6c2", "B":"#f7b6c2", "C":"#f7b6c2",
    "D":"#8cccf0", "E":"#eee5a4", "F":"#d9a0d4",
    "G":"#f4c7a8", "H":"#91df91", "I":"#9abd9a",
}

def _rotate_xy(x, y, cx, cy, deg):
    r = math.radians(deg)
    dx, dy = x-cx, y-cy
    return cx + dx*math.cos(r)-dy*math.sin(r), cy + dx*math.sin(r)+dy*math.cos(r)

def _gallery_split_index(floor, name):
    for raw_key, raw_rows in GALLERY_RAW[floor].items():
        if raw_key.startswith(name + "_front") or raw_key.startswith(name + "_f"):
            return len([t for t in raw_rows.split(',') if t.strip()])
    return None

def draw_gallery_seat_map(floor, block=None, row=None, seat=None):
    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    ax.set_facecolor("#ffffff")

    # 4階・5階は白紙の画像の上に「開発段階」ラベルを表示
    if floor in ("4階", "5階"):
        ax.set_xlim(-7.0, 7.0)
        ax.set_ylim(-5.7, 6.6)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
        ax.set_title(f"{floor} 座席表", fontsize=15, weight="bold", pad=10)
        ax.text(
            0.0, 0.45, "開発段階",
            ha="center", va="center", fontsize=34, weight="bold",
            color="#4b5563",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f3f4f6", edgecolor="#9ca3af", linewidth=2.0),
            zorder=30
        )
        fig.tight_layout()
        return fig

    # 3階：壁や出入り口の描写はなし
    prefix = {"3階":"1", "4階":"2", "5階":"3"}[floor]
    layout = GALLERY_LAYOUT_3F if floor == "3階" else GALLERY_LAYOUT_OTHER
    for letter in "ABCDEFGHI":
        name = prefix + letter
        rows = GALLERY_SEATS[floor].get(name, [])
        if not rows:
            continue
        cx, cy, angle = layout[letter]
        split_index = _gallery_split_index(floor, name)

        if floor == "3階":
            seat_pitch = 0.08
            max_seat = max(last for first, last in rows)
            row_step = 0.15
            thickness = 0.075
            back_gap = 0.30
            for idx, (first, last) in enumerate(rows):
                count = last - first + 1

                # front/backの座席数と位置を計算
                front_rows = (
                    rows[:split_index]
                    if split_index is not None else rows
                )
                back_rows = (
                    rows[split_index:]
                    if split_index is not None else []
                )

                local_y = (idx - (len(rows)-1)/2) * row_step
                is_back = split_index is not None and idx >= split_index

                if is_back:
                    local_y += back_gap

                front_half = (
                    max(last - first + 1 for first, last in front_rows)
                    * seat_pitch / 2
                    if front_rows else 0
                )

                if back_rows and name != "1E":
                    back_centers = []
                    for bf, bl in back_rows:
                        back_count = bl - bf + 1
                        if name in {"1A", "1B", "1C", "1D"}:
                            back_centers.append(-back_count * seat_pitch / 2)
                        else:
                            back_centers.append(back_count * seat_pitch / 2)
                    back_shift = -sum(back_centers) / len(back_centers)
                else:
                    back_shift = 0

                if name == "1E" or not is_back:
                    x0 = -count * seat_pitch / 2
                    x1 = count * seat_pitch / 2

                # B：左端を2席分内側へ
                elif name == "1B" and idx == len(rows) - 1:
                    x0 = -front_half + 4 * seat_pitch
                    x1 = x0 + count * seat_pitch

                # H：右端を2席分内側へ
                elif name == "1H" and idx == len(rows) - 1:
                    x1 = front_half - 4 * seat_pitch
                    x0 = x1 - count * seat_pitch

                # D：左端を1席分外側へ
                elif name == "1D" and idx == len(rows) - 1:
                    x0 = -front_half - 2.3 * seat_pitch
                    x1 = x0 + count * seat_pitch

                # F：右端を1席分外側へ
                elif name == "1F" and idx == len(rows) - 1:
                    x1 = front_half + 2.3 * seat_pitch
                    x0 = x1 - count * seat_pitch

                # A～Dの後方エリアは右寄せ
                elif name in {"1A", "1B", "1C", "1D"}:
                    x0 = -count * seat_pitch + back_shift
                    x1 = back_shift

                # F～Iの後方エリアは左寄せ
                else:
                    x0 = back_shift
                    x1 = count * seat_pitch + back_shift

                pts = [(x0,local_y-thickness),(x1,local_y-thickness),
                       (x1,local_y+thickness),(x0,local_y+thickness)]
                pts = [_rotate_xy(px,py,0,0,angle) for px,py in pts]
                pts = [(px+cx,py+cy) for px,py in pts]
                selected_row = (name == block and idx+1 == row)
                poly = patches.Polygon(pts, closed=True, edgecolor="#333333", linewidth=0.45,
                                       facecolor="#ff5555" if selected_row else GALLERY_COLORS[letter],
                                       alpha=0.96, zorder=3)
                ax.add_patch(poly)
                if selected_row and seat is not None and first <= seat <= last:
                    mx = x0 + (seat-first+0.5)*seat_pitch
                    my = local_y
                    mx, my = _rotate_xy(mx,my,0,0,angle)
                    ax.scatter([mx+cx],[my+cy],s=40,c="#111827",edgecolors="white",linewidths=0.8,zorder=10)

        ax.text(cx, cy + 0.02, name, ha="center", va="center", fontsize=9, weight="bold", color="#243247",
                bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=1.0), zorder=12)

    ax.set_title(f"{floor} 座席表", fontsize=15, weight="bold", pad=10)
    if floor == "3階":
        ax.text(
            0.0, 0.45, "開発段階",
            ha="center", va="center", fontsize=34, weight="bold",
            color="#4b5563", alpha=0.85,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f3f4f6", edgecolor="#9ca3af", linewidth=2.0, alpha=0.9),
            zorder=30
        )
        ax.set_xlim(-7.0, 7.0)
        ax.set_ylim(-5.7, 6.6)
        ax.set_aspect("auto")
    else:
        ax.set_xlim(-7.0, 7.0)
        ax.set_ylim(-5.7, 6.6)
        ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
    fig.tight_layout()
    return fig


# ==========================
# 統合型 Streamlit アプリ（状態保持UI）
# ==========================

FLOOR_ORDER = ["2階", "3階", "4階", "5階"]
START_POINTS = ["アリーナゲート", "AL4", "AL3", "AL2", "AR3", "AR2", "2Fロビー", "3Fロビー", "4Fロビー", "5Fロビー"]


def _blocks_for_floor(floor_name):
    if floor_name == "2階":
        return ["XA", "XB", "XC", "A", "B", "C", "D", "E", "F"]
    pfx = {"3階": "1", "4階": "2", "5階": "3"}[floor_name]
    return [pfx + ch for ch in "ABCDEFGHI"]


def _init_session_state():
    defaults = {
        "start_point": "アリーナゲート",
        "dest_floor": "2階",
        "dest_block": "XA",
        "dest_row": 1,
        "dest_seat": 1,
        "view_floor": "2階",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _on_dest_floor_change():
    """目的フロア変更時：そのフロアのブロック一覧に適合させ、表示フロアも目的フロアへ合わせる"""
    new_floor = st.session_state["dest_floor"]
    valid_blocks = _blocks_for_floor(new_floor)
    if st.session_state["dest_block"] not in valid_blocks:
        st.session_state["dest_block"] = valid_blocks[0]
    st.session_state["view_floor"] = new_floor


def _on_dest_seat_input_change():
    """目的座席（ブロック・列・席）の変更時：目的フロアのマップを表示対象にする"""
    st.session_state["view_floor"] = st.session_state["dest_floor"]


st.set_page_config(page_title="東京ガーデンシアター 館内ナビ", page_icon="🗺️", layout="wide")
_init_session_state()

st.title("🗺️ 東京ガーデンシアター 館内ナビ")
st.caption("フロアを切り替えても現在地と目的の座席は保持されます。スマホ・PCどちらでも確認しやすいレイアウトです。")

# 1. 出発地点と目的座席の入力エリア（st.session_state で全フロア共通保持）
with st.container(border=True):
    st.markdown("#### 出発地点・目的座席の設定")
    r1_c1, r1_c2, r1_c3 = st.columns([1.3, 1.0, 1.0])
    with r1_c1:
        start_point = st.selectbox(
            "現在地・出発地点",
            START_POINTS,
            key="start_point",
        )
    with r1_c2:
        dest_floor = st.selectbox(
            "目的フロア",
            FLOOR_ORDER,
            key="dest_floor",
            on_change=_on_dest_floor_change,
        )
    block_options = _blocks_for_floor(dest_floor)
    if st.session_state["dest_block"] not in block_options:
        st.session_state["dest_block"] = block_options[0]
    with r1_c3:
        dest_block = st.selectbox(
            "ブロック",
            block_options,
            key="dest_block",
            on_change=_on_dest_seat_input_change,
        )

    r2_c1, r2_c2, r2_c3 = st.columns([1.0, 1.0, 1.3])
    with r2_c1:
        dest_row = st.number_input(
            "列番号",
            min_value=1,
            max_value=40,
            step=1,
            key="dest_row",
            on_change=_on_dest_seat_input_change,
        )
    with r2_c2:
        dest_seat = st.number_input(
            "席番号",
            min_value=1,
            max_value=40,
            step=1,
            key="dest_seat",
            on_change=_on_dest_seat_input_change,
        )
    with r2_c3:
        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
        if st.button("目的フロアのマップを表示", use_container_width=True):
            st.session_state["view_floor"] = st.session_state["dest_floor"]
            st.rerun()

# 2. 表示フロア切り替え（選択中の現在地・目的座席はリセットされない）
view_floor = st.radio(
    "表示するフロア（選択内容は保持されます）",
    FLOOR_ORDER,
    horizontal=True,
    format_func=lambda v: ("← " if v == "2階" else "") + v + (" →" if v == "5階" else ""),
    key="view_floor",
)

# 目的座席の有効判定
dest_found = False
found_2f_block = None

if dest_floor == "2階":
    block_map_2f = {
        "XA": ["XA"], "XB": ["XB"], "XC": ["XC"],
        "A": ["A_left", "A_right"], "B": ["B"], "C": ["C_left", "C_right"],
        "D": ["D_left", "D_right"], "E": ["E"], "F": ["F_left", "F_right"],
    }
    for internal in block_map_2f.get(dest_block, []):
        rows = block_dict_map[internal][internal]
        if int(dest_row) in rows:
            a, b = rows[int(dest_row)]
            if a <= int(dest_seat) <= b:
                found_2f_block = internal
                dest_found = True
                break
else:
    all_rows = GALLERY_SEATS.get(dest_floor, {}).get(dest_block, [])
    dest_found = (
        1 <= int(dest_row) <= len(all_rows)
        and all_rows[int(dest_row) - 1][0] <= int(dest_seat) <= all_rows[int(dest_row) - 1][1]
    )

route_info_2f = None
if dest_found and dest_floor == "2階":
    route_info_2f = get_2f_route_info(start_point, found_2f_block, int(dest_row), int(dest_seat))

st.divider()

# 3. マップ表示＆移動ルート案内
map_col, info_col = st.columns([2.2, 1.0])

with map_col:
    st.subheader(f"{view_floor} フロアマップ・座席表")
    if dest_found:
        if view_floor == dest_floor:
            st.success(f"目的地：{dest_floor} {dest_block}ブロック・{int(dest_row)}列・{int(dest_seat)}番")
        else:
            st.info(
                f"現在 **{view_floor}** を表示中（選択中の目的地：{dest_floor} {dest_block}ブロック・{int(dest_row)}列・{int(dest_seat)}番）"
            )
    else:
        st.error("指定したブロック・列・席番号は登録データにありません。入力を確認してください。")

    if view_floor == "2階":
        show_2f_highlight = (dest_found and dest_floor == "2階")
        fig = draw_map(
            highlight_block=found_2f_block if show_2f_highlight else None,
            highlight_row=int(dest_row) if show_2f_highlight else None,
            highlight_seat=int(dest_seat) if show_2f_highlight else None,
            route_points=route_info_2f["points"] if (show_2f_highlight and route_info_2f) else None,
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("青線：通路に沿った移動経路／緑点：出発位置／赤列・黒点：目的の列と座席")
    else:
        show_gal_highlight = (dest_found and dest_floor == view_floor)
        fig = draw_gallery_seat_map(
            view_floor,
            dest_block if show_gal_highlight else None,
            int(dest_row) if show_gal_highlight else None,
            int(dest_seat) if show_gal_highlight else None,
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        if view_floor == "3階":
            st.caption("赤色：選択した列／黒い点：指定した座席のおおよその位置（3〜5Fは現在開発段階です）")
        else:
            st.caption("4F・5Fの座席表およびルート案内は現在開発段階です。")

with info_col:
    st.subheader("移動ルート")
    st.markdown(f"**出発：** {start_point}")
    st.markdown(f"**目的：** {dest_floor} {dest_block}ブロック {int(dest_row)}列 {int(dest_seat)}番")

    if dest_found:
        if dest_floor == "2階" and route_info_2f:
            used_gate = route_info_2f["gate"]
            step = 1
            if start_point in ("3Fロビー", "4Fロビー", "5Fロビー"):
                src_f = start_point.replace("ロビー", "")
                st.write(f"{step}. {src_f}ロビー から {src_f} ESC へ進む")
                step += 1
                st.write(f"{step}. 2F ESC を降りて 2Fロビー（ホワイエ）へ進む")
                step += 1
            elif start_point == "アリーナゲート":
                st.write(f"{step}. アリーナゲート から 2Fロビー（ホワイエ）へ進む")
                step += 1
            elif start_point == "2Fロビー":
                st.write(f"{step}. 2Fロビー（ホワイエ）から外周通路へ進む")
                step += 1

            if used_gate and start_point not in ("AL4", "AL3", "AL2", "AR3", "AR2"):
                st.write(f"{step}. 出入り口 **{used_gate}** を通って客席エリアに入る")
                step += 1
            elif start_point in ("AL4", "AL3", "AL2", "AR3", "AR2"):
                st.write(f"{step}. 出入り口 **{start_point}** から客席エリアに入る")
                step += 1

            st.write(f"{step}. ブロック間通路を進み、{dest_block}ブロック {int(dest_row)}列・{int(dest_seat)}番へ")
        else:
            st.info(f"{dest_floor} の詳細ルート案内は現在開発段階です。")
    else:
        st.info("有効な座席を選択すると、移動ルートを表示します。")

    st.divider()
    st.caption("※フロアを切り替えても入力した現在地と座席は保持されます。")
