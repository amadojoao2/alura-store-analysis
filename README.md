# 🛍️ Alura Store -- Data Analysis Challenge

Análise de dados de vendas de quatro unidades da Alura Store com o
objetivo de identificar qual loja possui o pior desempenho e deve ser
considerada para venda.

Este projeto realiza ingestão, limpeza, análise exploratória, geração de
métricas executivas e visualizações, utilizando apenas Python.

------------------------------------------------------------------------

## 🎯 Objetivo

A empresa **Alura Store** possui quatro unidades e deseja avaliar qual
delas apresenta menor desempenho comercial.

Foram analisados dados de:

-   vendas
-   produtos
-   avaliações de clientes
-   frete
-   formas de pagamento
-   localização das compras

Perguntas respondidas:

-   Qual loja gera mais receita?
-   Qual loja possui melhores avaliações?
-   Qual loja possui maior custo de frete?
-   Qual loja possui maior ticket médio?
-   Qual loja apresenta pior desempenho geral?

No final é calculado um **score executivo** para recomendar qual loja
deve ser vendida.

------------------------------------------------------------------------

## 📂 Dataset

Repositório oficial:

https://github.com/alura-es-cursos/challenge1-data-science

Arquivos:

-   loja_1.csv
-   loja_2.csv
-   loja_3.csv
-   loja_4.csv

Cada arquivo representa uma unidade da loja.

### Principais colunas

  coluna                   descrição
  ------------------------ -----------------
  Produto                  nome do produto
  Categoria do Produto     categoria
  Preço                    valor
  Frete                    custo de frete
  Data da Compra           data da venda
  Vendedor                 vendedor
  Local da compra          cidade/estado
  Avaliação da compra      avaliação
  Tipo de pagamento        método
  Quantidade de parcelas   parcelas
  lat / lon                coordenadas

------------------------------------------------------------------------

## 🏗️ Arquitetura

    CSV (GitHub)
         │
         ▼
    Python (Pandas)
         │
         ▼
    Limpeza de dados
         │
         ▼
    Criação de métricas
         │
         ▼
    Score das lojas
         │
         ▼
    Relatório e gráficos

------------------------------------------------------------------------

## ⚙️ Tecnologias

-   Python
-   Pandas
-   NumPy
-   Matplotlib

Instalação:

    pip install pandas numpy matplotlib

------------------------------------------------------------------------

## 🚀 Execução

Clone o projeto:

    git clone https://github.com/amadojoao2/alura-store-analysis

Entre na pasta:

    cd alura-store-analysis

Instale dependências:

    pip install pandas numpy matplotlib

Execute:

    python alura_store_analysis.py

------------------------------------------------------------------------

## 📊 Métricas

### Receita

-   Receita total
-   Receita de produtos
-   Receita de frete

### Performance comercial

-   Ticket médio
-   Preço médio
-   Quantidade de vendas

### Experiência do cliente

-   Avaliação média

### Logística

-   Frete médio

### Portfólio

-   Número de categorias
-   Número de produtos distintos

------------------------------------------------------------------------

## 🧮 Score Executivo

  Métrica           Peso
  ----------------- ------
  Receita total     45%
  Avaliação média   20%
  Ticket médio      20%
  Frete médio       15%

Frete é **invertido**, pois menor frete é melhor.

------------------------------------------------------------------------

## 📁 Saídas

### Tabelas

-   alura_store_base_consolidada.csv
-   resumo_executivo_lojas.csv
-   receita_por_loja_categoria.csv
-   top_5_produtos_por_loja.csv
-   bottom_5_produtos_por_loja.csv
-   mix_pagamentos_por_loja.csv
-   serie_temporal_receita_mensal.csv
-   score_final_lojas.csv

### Gráficos

-   receita_total_por_loja.png
-   avaliacao_media_por_loja.png
-   frete_medio_por_loja.png
-   top_categorias_por_loja.png
-   receita_mensal_por_loja.png
-   score_final_por_loja.png

### Relatório

-   relatorio_executivo.txt

------------------------------------------------------------------------

## 🧠 Insights

Permite identificar:

-   lojas com menor desempenho
-   categorias mais lucrativas
-   produtos mais vendidos
-   impacto do frete nas vendas
-   relação entre avaliação e receita

------------------------------------------------------------------------

## 📌 Resultado Esperado

Exemplo:

> Recomenda-se considerar a venda da **Loja 4**, pois apresentou o menor
> score executivo.

------------------------------------------------------------------------

## 📈 Evoluções

Possíveis melhorias:

**Dashboard** - Streamlit - Plotly

**Pipelines** - Prefect - Airflow

**Banco analítico** - Postgres - DuckDB

**Arquitetura** - bronze → silver → gold

------------------------------------------------------------------------

## 👨‍💻 João Paulo Borges

Projeto desenvolvido para o **Challenge Data Science -- Alura**.
