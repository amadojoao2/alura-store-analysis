from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================
BASE_URL = (
    "https://raw.githubusercontent.com/"
    "alura-es-cursos/challenge1-data-science/main/"
    "base-de-dados-challenge-1"
)

CSV_URLS = {
    "Loja 1": f"{BASE_URL}/loja_1.csv",
    "Loja 2": f"{BASE_URL}/loja_2.csv",
    "Loja 3": f"{BASE_URL}/loja_3.csv",
    "Loja 4": f"{BASE_URL}/loja_4.csv",
}

OUTPUT_DIR = Path("output_alura_store")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# UTIL
# ============================================================
def snake_case(text: str) -> str:
    """Converte nomes de colunas para snake_case simples."""
    text = (
        text.strip()
        .lower()
        .replace("ç", "c")
        .replace("ã", "a")
        .replace("á", "a")
        .replace("à", "a")
        .replace("â", "a")
        .replace("é", "e")
        .replace("ê", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ô", "o")
        .replace("õ", "o")
        .replace("ú", "u")
    )
    for old, new in {
        " ": "_",
        "-": "_",
        "/": "_",
        ".": "",
        "(": "",
        ")": "",
    }.items():
        text = text.replace(old, new)

    while "__" in text:
        text = text.replace("__", "_")

    return text.strip("_")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Padroniza colunas para snake_case."""
    df = df.copy()
    df.columns = [snake_case(col) for col in df.columns]
    return df


def min_max_scale(series: pd.Series, reverse: bool = False) -> pd.Series:
    """Escala entre 0 e 1. reverse=True inverte para métricas onde menor é melhor."""
    s = series.astype(float)
    if s.nunique(dropna=True) <= 1:
        scaled = pd.Series(1.0, index=s.index)
    else:
        scaled = (s - s.min()) / (s.max() - s.min())
    return 1 - scaled if reverse else scaled


# ============================================================
# INGESTAO
# ============================================================
def load_store_data() -> pd.DataFrame:
    """Lê os 4 CSVs, adiciona a coluna loja e concatena tudo."""
    frames = []

    for store_name, url in CSV_URLS.items():
        df = pd.read_csv(url)
        df = normalize_columns(df)
        df["loja"] = store_name
        frames.append(df)

    full_df = pd.concat(frames, ignore_index=True)
    return full_df


# ============================================================
# LIMPEZA / PREPARACAO
# ============================================================
def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Datas
    if "data_da_compra" in df.columns:
        df["data_da_compra"] = pd.to_datetime(df["data_da_compra"], errors="coerce")
        df["ano_mes"] = df["data_da_compra"].dt.to_period("M").astype("string")
        df["ano"] = df["data_da_compra"].dt.year
        df["mes"] = df["data_da_compra"].dt.month

    # Numericos mais prováveis do dataset
    numeric_cols = [
        "preco",
        "frete",
        "avaliacao_da_compra",
        "quantidade_de_parcelas",
        "lat",
        "lon",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Categoria / produto / local
    text_cols = [
        "produto",
        "categoria_do_produto",
        "vendedor",
        "local_da_compra",
        "tipo_de_pagamento",
        "loja",
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    # Receita bruta da linha
    if "preco" in df.columns and "frete" in df.columns:
        df["receita_total_item"] = df["preco"].fillna(0) + df["frete"].fillna(0)
    elif "preco" in df.columns:
        df["receita_total_item"] = df["preco"].fillna(0)
    else:
        df["receita_total_item"] = 0

    return df


# ============================================================
# METRICAS EXECUTIVAS
# ============================================================
def build_executive_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Resumo principal por loja."""
    group = df.groupby("loja", dropna=False)

    summary = pd.DataFrame(index=sorted(df["loja"].dropna().unique()))

    summary["qtd_vendas"] = group.size()
    summary["faturamento_produtos"] = group["preco"].sum(min_count=1) if "preco" in df.columns else np.nan
    summary["frete_total"] = group["frete"].sum(min_count=1) if "frete" in df.columns else np.nan
    summary["receita_total"] = group["receita_total_item"].sum(min_count=1)
    summary["ticket_medio"] = group["receita_total_item"].mean()
    summary["avaliacao_media"] = (
        group["avaliacao_da_compra"].mean() if "avaliacao_da_compra" in df.columns else np.nan
    )
    summary["frete_medio"] = group["frete"].mean() if "frete" in df.columns else np.nan
    summary["preco_medio_produto"] = group["preco"].mean() if "preco" in df.columns else np.nan
    summary["qtd_categorias"] = (
        group["categoria_do_produto"].nunique() if "categoria_do_produto" in df.columns else np.nan
    )
    summary["qtd_produtos_distintos"] = (
        group["produto"].nunique() if "produto" in df.columns else np.nan
    )

    summary = summary.sort_values("receita_total", ascending=False)

    return summary.reset_index()


def build_category_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Receita por loja x categoria."""
    required = {"loja", "categoria_do_produto", "receita_total_item"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    out = (
        df.groupby(["loja", "categoria_do_produto"], dropna=False)["receita_total_item"]
        .sum()
        .reset_index()
        .sort_values(["loja", "receita_total_item"], ascending=[True, False])
    )
    return out


def build_best_and_worst_products(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Produtos mais e menos vendidos por quantidade de registros."""
    required = {"loja", "produto"}
    if not required.issubset(df.columns):
        return pd.DataFrame(), pd.DataFrame()

    product_stats = (
        df.groupby(["loja", "produto"], dropna=False)
        .agg(
            qtd_vendas=("produto", "size"),
            receita_total=("receita_total_item", "sum"),
            avaliacao_media=("avaliacao_da_compra", "mean")
            if "avaliacao_da_compra" in df.columns else ("produto", "size"),
        )
        .reset_index()
    )

    best = (
        product_stats.sort_values(["loja", "qtd_vendas", "receita_total"], ascending=[True, False, False])
        .groupby("loja", as_index=False)
        .head(5)
        .reset_index(drop=True)
    )

    worst = (
        product_stats.sort_values(["loja", "qtd_vendas", "receita_total"], ascending=[True, True, True])
        .groupby("loja", as_index=False)
        .head(5)
        .reset_index(drop=True)
    )

    return best, worst


def build_payment_mix(df: pd.DataFrame) -> pd.DataFrame:
    """Distribuição de pagamentos por loja."""
    required = {"loja", "tipo_de_pagamento"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    out = (
        df.groupby(["loja", "tipo_de_pagamento"], dropna=False)
        .size()
        .reset_index(name="qtd_vendas")
    )

    out["pct_loja"] = (
        out.groupby("loja")["qtd_vendas"].transform(lambda s: s / s.sum())
    )

    return out.sort_values(["loja", "qtd_vendas"], ascending=[True, False])


def build_time_series(df: pd.DataFrame) -> pd.DataFrame:
    """Receita mensal por loja."""
    required = {"loja", "ano_mes", "receita_total_item"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    out = (
        df.groupby(["ano_mes", "loja"], dropna=False)["receita_total_item"]
        .sum()
        .reset_index()
        .sort_values(["ano_mes", "loja"])
    )
    return out


# ============================================================
# SCORE EXECUTIVO
# ============================================================
def build_store_score(summary: pd.DataFrame) -> pd.DataFrame:
    """
    Cria score final para decidir qual loja tem pior desempenho.
    Regra:
      - maior receita_total = melhor
      - maior avaliacao_media = melhor
      - menor frete_medio = melhor
      - maior ticket_medio = melhor
    """
    score = summary.copy()

    score["score_receita"] = min_max_scale(score["receita_total"])
    score["score_avaliacao"] = min_max_scale(score["avaliacao_media"])
    score["score_frete"] = min_max_scale(score["frete_medio"], reverse=True)
    score["score_ticket"] = min_max_scale(score["ticket_medio"])

    # pesos executivos
    score["score_final"] = (
        score["score_receita"] * 0.45
        + score["score_avaliacao"] * 0.20
        + score["score_frete"] * 0.15
        + score["score_ticket"] * 0.20
    )

    score = score.sort_values("score_final", ascending=True).reset_index(drop=True)
    score["ranking_desempenho"] = np.arange(1, len(score) + 1)

    return score


def build_recommendation_text(score_df: pd.DataFrame) -> str:
    worst = score_df.iloc[0]
    best = score_df.iloc[-1]

    return (
        f"Recomendação: considerar a venda da {worst['loja']}, pois ela apresentou "
        f"o menor score executivo ({worst['score_final']:.3f}). "
        f"A melhor loja no comparativo foi a {best['loja']} "
        f"com score {best['score_final']:.3f}."
    )


# ============================================================
# EXPORTS
# ============================================================
def export_tables(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    category_sales: pd.DataFrame,
    best_products: pd.DataFrame,
    worst_products: pd.DataFrame,
    payment_mix: pd.DataFrame,
    time_series: pd.DataFrame,
    score_df: pd.DataFrame,
) -> None:
    df.to_csv(OUTPUT_DIR / "alura_store_base_consolidada.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "resumo_executivo_lojas.csv", index=False)
    category_sales.to_csv(OUTPUT_DIR / "receita_por_loja_categoria.csv", index=False)
    best_products.to_csv(OUTPUT_DIR / "top_5_produtos_por_loja.csv", index=False)
    worst_products.to_csv(OUTPUT_DIR / "bottom_5_produtos_por_loja.csv", index=False)
    payment_mix.to_csv(OUTPUT_DIR / "mix_pagamentos_por_loja.csv", index=False)
    time_series.to_csv(OUTPUT_DIR / "serie_temporal_receita_mensal.csv", index=False)
    score_df.to_csv(OUTPUT_DIR / "score_final_lojas.csv", index=False)


# ============================================================
# GRAFICOS
# ============================================================
def plot_revenue_by_store(summary: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))
    plt.bar(summary["loja"], summary["receita_total"])
    plt.title("Receita total por loja")
    plt.xlabel("Loja")
    plt.ylabel("Receita total")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_receita_total_por_loja.png", dpi=150)
    plt.close()


def plot_avg_rating(summary: pd.DataFrame) -> None:
    if "avaliacao_media" not in summary.columns:
        return

    plt.figure(figsize=(10, 6))
    plt.bar(summary["loja"], summary["avaliacao_media"])
    plt.title("Avaliação média por loja")
    plt.xlabel("Loja")
    plt.ylabel("Avaliação média")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_avaliacao_media_por_loja.png", dpi=150)
    plt.close()


def plot_avg_freight(summary: pd.DataFrame) -> None:
    if "frete_medio" not in summary.columns:
        return

    plt.figure(figsize=(10, 6))
    plt.bar(summary["loja"], summary["frete_medio"])
    plt.title("Frete médio por loja")
    plt.xlabel("Loja")
    plt.ylabel("Frete médio")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_frete_medio_por_loja.png", dpi=150)
    plt.close()


def plot_top_categories(category_sales: pd.DataFrame) -> None:
    if category_sales.empty:
        return

    top_cat = (
        category_sales.sort_values(["loja", "receita_total_item"], ascending=[True, False])
        .groupby("loja")
        .head(5)
        .copy()
    )

    stores = top_cat["loja"].drop_duplicates().tolist()

    for loja in stores:
        temp = top_cat[top_cat["loja"] == loja].sort_values("receita_total_item", ascending=True)

        plt.figure(figsize=(10, 6))
        plt.barh(temp["categoria_do_produto"], temp["receita_total_item"])
        plt.title(f"Top 5 categorias por receita - {loja}")
        plt.xlabel("Receita")
        plt.ylabel("Categoria")
        plt.tight_layout()
        filename = f"04_top_categorias_{loja.lower().replace(' ', '_')}.png"
        plt.savefig(OUTPUT_DIR / filename, dpi=150)
        plt.close()


def plot_monthly_revenue(time_series: pd.DataFrame) -> None:
    if time_series.empty:
        return

    pivot = time_series.pivot(index="ano_mes", columns="loja", values="receita_total_item").fillna(0)

    plt.figure(figsize=(12, 6))
    for loja in pivot.columns:
        plt.plot(pivot.index.astype(str), pivot[loja], marker="o", label=loja)

    plt.title("Receita mensal por loja")
    plt.xlabel("Ano-Mês")
    plt.ylabel("Receita")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "05_receita_mensal_por_loja.png", dpi=150)
    plt.close()


def plot_final_score(score_df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))
    ordered = score_df.sort_values("score_final", ascending=True)
    plt.bar(ordered["loja"], ordered["score_final"])
    plt.title("Score executivo final por loja")
    plt.xlabel("Loja")
    plt.ylabel("Score final")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "06_score_final_por_loja.png", dpi=150)
    plt.close()


# ============================================================
# RELATORIO TEXTO
# ============================================================
def export_text_report(summary: pd.DataFrame, score_df: pd.DataFrame) -> None:
    recommendation = build_recommendation_text(score_df)

    top_revenue = summary.sort_values("receita_total", ascending=False).iloc[0]
    low_revenue = summary.sort_values("receita_total", ascending=True).iloc[0]

    best_rating = summary.sort_values("avaliacao_media", ascending=False).iloc[0]
    low_rating = summary.sort_values("avaliacao_media", ascending=True).iloc[0]

    low_freight = summary.sort_values("frete_medio", ascending=True).iloc[0]
    high_freight = summary.sort_values("frete_medio", ascending=False).iloc[0]

    lines = [
        "RELATORIO EXECUTIVO - ALURA STORE",
        "=" * 60,
        "",
        "1. PRINCIPAIS ACHADOS",
        f"- Maior receita total: {top_revenue['loja']} -> {top_revenue['receita_total']:.2f}",
        f"- Menor receita total: {low_revenue['loja']} -> {low_revenue['receita_total']:.2f}",
        f"- Melhor avaliacao media: {best_rating['loja']} -> {best_rating['avaliacao_media']:.2f}",
        f"- Pior avaliacao media: {low_rating['loja']} -> {low_rating['avaliacao_media']:.2f}",
        f"- Menor frete medio: {low_freight['loja']} -> {low_freight['frete_medio']:.2f}",
        f"- Maior frete medio: {high_freight['loja']} -> {high_freight['frete_medio']:.2f}",
        "",
        "2. RECOMENDACAO",
        recommendation,
        "",
        "3. RANKING FINAL",
    ]

    ordered = score_df.sort_values("score_final", ascending=False).reset_index(drop=True)
    for i, row in ordered.iterrows():
        lines.append(
            f"{i+1}. {row['loja']} | score={row['score_final']:.3f} | "
            f"receita={row['receita_total']:.2f} | "
            f"avaliacao={row['avaliacao_media']:.2f} | "
            f"frete_medio={row['frete_medio']:.2f}"
        )

    report_path = OUTPUT_DIR / "relatorio_executivo.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")


# ============================================================
# MAIN
# ============================================================
def main() -> None:
    # 1) carga
    df_raw = load_store_data()

    # 2) preparo
    df = prepare_data(df_raw)

    # 3) analises
    summary = build_executive_summary(df)
    category_sales = build_category_sales(df)
    best_products, worst_products = build_best_and_worst_products(df)
    payment_mix = build_payment_mix(df)
    time_series = build_time_series(df)
    score_df = build_store_score(summary)

    # 4) exports de tabelas
    export_tables(
        df=df,
        summary=summary,
        category_sales=category_sales,
        best_products=best_products,
        worst_products=worst_products,
        payment_mix=payment_mix,
        time_series=time_series,
        score_df=score_df,
    )

    # 5) graficos
    plot_revenue_by_store(summary)
    plot_avg_rating(summary)
    plot_avg_freight(summary)
    plot_top_categories(category_sales)
    plot_monthly_revenue(time_series)
    plot_final_score(score_df)

    # 6) relatorio
    export_text_report(summary, score_df)

    # 7) console
    print("\nResumo executivo por loja:")
    print(summary.to_string(index=False))

    print("\nScore final:")
    print(score_df[[
        "loja",
        "score_final",
        "ranking_desempenho",
        "receita_total",
        "avaliacao_media",
        "frete_medio",
        "ticket_medio",
    ]].to_string(index=False))

    print("\n" + build_recommendation_text(score_df))
    print(f"\nArquivos gerados em: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()