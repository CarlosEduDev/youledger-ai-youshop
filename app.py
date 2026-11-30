import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Interface Streamlit
st.set_page_config(
    page_title="YouLedger AI | Conciliação Semântica",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
    <style>
    .main-header {
        background-color: #0D254C;
        padding: 1.5rem 2rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 1.5rem;
        border-left: 8px solid #8CE000;
    }
    .main-header h1 {
        color: #FFFFFF;
        margin: 0;
        font-size: 2rem;
    }
    .main-header p {
        color: #D0D9E6;
        margin: 0.3rem 0 0 0;
        font-size: 1rem;
    }
    .badge-lime {
        background-color: #8CE000;
        color: #0D254C;
        padding: 3px 10px;
        border-radius: 12px;
        font-weight: bold;
        font-size: 0.8rem;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <div class="main-header">
        <span class="badge-lime">MVP • DESAFIO DE INOVAÇÃO YOUSHOP 2027</span>
        <h1>YouLedger AI — Conciliação Semântica & Auditoria</h1>
        <p>Motor híbrido: Inteligência Semântica para Schema & Entity Matching + Python Determinístico para Validação Contábil</p>
    </div>
""", unsafe_allow_html=True)

def carregar_dados_exemplo():
    # Base 1: Ledger Interno da Plataforma YouShop
    df_interno = pd.DataFrame([
        {
            "id_venda": "YS-90412",
            "data": "2026-11-28",
            "produtor": "GlowSkin Cosméticos",
            "produto": "Kit Sérum Vitamina C + Hidratante",
            "creator": "@camila.beauty",
            "valor_bruto": 249.90,
            "comissao_creator": 49.98,
            "taxa_gateway_esperada": 9.97,
            "valor_liquido_esperado": 189.95,
            "status_interno": "APROVADA"
        },
        {
            "id_venda": "YS-90415",
            "data": "2026-11-28",
            "produtor": "NutriPeak Suplementos",
            "produto": "Whey Protein Isolado 900g",
            "creator": "@lucas.fit",
            "valor_bruto": 189.00,
            "comissao_creator": 28.35,
            "taxa_gateway_esperada": 7.54,
            "valor_liquido_esperado": 153.11,
            "status_interno": "ESTORNO_PARCIAL"
        },
        {
            "id_venda": "YS-90419",
            "data": "2026-11-29",
            "produtor": "CodeMaster Academy",
            "produto": "Formação Fullstack & IA",
            "creator": "@dev.rafael",
            "valor_bruto": 497.00,
            "comissao_creator": 149.10,
            "taxa_gateway_esperada": 19.83,
            "valor_liquido_esperado": 328.07,
            "status_interno": "APROVADA"
        },
        {
            "id_venda": "YS-90423",
            "data": "2026-11-29",
            "produtor": "BioHair Oficial",
            "produto": "Tônico Capilar Antiqueda",
            "creator": "@ana.cuidados",
            "valor_bruto": 139.90,
            "comissao_creator": 27.98,
            "taxa_gateway_esperada": 5.58,
            "valor_liquido_esperado": 106.34,
            "status_interno": "APROVADA"
        },
        {
            "id_venda": "YS-90430",
            "data": "2026-11-30",
            "produtor": "FitHome Equipamentos",
            "produto": "Kit Elásticos de Treino Pro",
            "creator": "@marina.wellness",
            "valor_bruto": 119.00,
            "comissao_creator": 17.85,
            "taxa_gateway_esperada": 4.75,
            "valor_liquido_esperado": 96.40,
            "status_interno": "CHARGEBACK_ABERTO"
        }
    ])

    df_gateway = pd.DataFrame([
        {
            "tx_gateway_id": "GTW-884102",
            "dt_liquidacao": "2026-11-28",
            "descricao_extrato": "LIQ VENDA GLOWSKIN KIT SERUM VIT C CAMILA",
            "gross_amount": 249.90,
            "mdr_fee": 9.97,
            "split_affiliate": 49.98,
            "net_settled": 189.95
        },
        {
            "tx_gateway_id": "GTW-884199",
            "dt_liquidacao": "2026-11-28",
            "descricao_extrato": "REFUND PARCIAL NUTRIPEAK WHEY ISOLADO LUCAS",
            "gross_amount": 189.00,
            "mdr_fee": 7.54,
            "split_affiliate": 14.18,  # Divergência proposital: comissão ajustada no estorno parcial
            "net_settled": 117.28
        },
        {
            "tx_gateway_id": "GTW-884250",
            "dt_liquidacao": "2026-11-29",
            "descricao_extrato": "PGTO DIGITAL CODEMASTER FORMACAO FULLSTACK RAFAEL",
            "gross_amount": 497.00,
            "mdr_fee": 19.83,
            "split_affiliate": 149.10,
            "net_settled": 328.07
        },
        {
            "tx_gateway_id": "GTW-884311",
            "dt_liquidacao": "2026-11-29",
            "descricao_extrato": "VENDA CARTAO BIOHAIR TONICO CAPILAR ANA",
            "gross_amount": 139.90,
            "mdr_fee": 7.20,  # Divergência proposital: tarifa cobrada acima do contrato (era 5.58)
            "split_affiliate": 27.98,
            "net_settled": 104.72
        },
        {
            "tx_gateway_id": "GTW-884405",
            "dt_liquidacao": "2026-11-30",
            "descricao_extrato": "DISPUTA CBK FITHOME ELASTICOS TREINO MARINA",
            "gross_amount": 119.00,
            "mdr_fee": 4.75,
            "split_affiliate": 17.85,
            "net_settled": 0.00
        }
    ])
    return df_interno, df_gateway


# CAMADA 1: ANONIMIZAÇÃO (LGPD) & NORMALIZAÇÃO
def anonimizar_pii(texto: str) -> str:
    """Remove CPF, CNPJ e e-mails antes de qualquer processamento semântico."""
    texto = re.sub(r'\d{3}\.\d{3}\.\d{3}-\d{2}', '[CPF_OCULTO]', str(texto))
    texto = re.sub(r'\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}', '[CNPJ_OCULTO]', texto)
    texto = re.sub(r'[\w\.-]+@[\w\.-]+\.\w+', '[EMAIL_OCULTO]', texto)
    return texto

def normalizar_texto_semantico(texto: str) -> str:
    texto = anonimizar_pii(texto).lower()
    texto = re.sub(r'[^a-z0-9\s]', ' ', texto)
    return re.sub(r'\s+', ' ', texto).strip()

# CAMADA 2: MATCHING SEMÂNTICO + VALIDAÇÃO DETERMINÍSTICA
def executar_conciliacao_hibrida(df_int: pd.DataFrame, df_gtw: pd.DataFrame) -> pd.DataFrame:
    # 1. Criação da assinatura textual para vetorização semântica (simula pgVector/Embeddings)
    assinaturas_internas = (
        df_int["produtor"] + " " + df_int["produto"] + " " + df_int["creator"]
    ).apply(normalizar_texto_semantico)

    assinaturas_gateway = df_gtw["descricao_extrato"].apply(normalizar_texto_semantico)

    vetorizador = TfidfVectorizer(ngram_range=(1, 2))
    matriz_int = vetorizador.fit_transform(assinaturas_internas)
    matriz_gtw = vetorizador.transform(assinaturas_gateway)

    # Matriz de similaridade de cosseno entre registros internos e extrato do gateway
    similaridades = cosine_similarity(matriz_int, matriz_gtw)

    resultados = []
    for idx_int, row_int in df_int.iterrows():
        scores = similaridades[idx_int]
        melhor_idx_gtw = int(np.argmax(scores))
        score_semantico = float(scores[melhor_idx_gtw])
        row_gtw = df_gtw.iloc[melhor_idx_gtw]

        # 2. Validação Matemática Determinística (Zero Alucinação)
        diff_liquido = round(row_gtw["net_settled"] - row_int["valor_liquido_esperado"], 2)
        diff_taxa = round(row_gtw["mdr_fee"] - row_int["taxa_gateway_esperada"], 2)

        # 3. Classificação de Auditoria e Explicabilidade
        if abs(diff_liquido) <= 0.02 and score_semantico >= 0.35:
            status_auditoria = "✅ Conciliado Automaticamente"
            explicacao = (
                f"Match semântico ({score_semantico:.0%}) confirmado entre '{row_int['id_venda']}' "
                f"e '{row_gtw['tx_gateway_id']}'. Valores líquidos e taxas batem exatamente."
            )
            acao_recomendada = "Nenhuma (Fechamento Automático)"
        elif row_int["status_interno"] in ["ESTORNO_PARCIAL", "CHARGEBACK_ABERTO"]:
            status_auditoria = "⚠️ Revisão Humana: Estorno / Disputa"
            explicacao = (
                f"Transação vinculada ({score_semantico:.0%}), mas possui status '{row_int['status_interno']}'. "
                f"Diferença líquida de R$ {diff_liquido:.2f} exige recálculo de split do creator ({row_int['creator']})."
            )
            acao_recomendada = "Validar retenção de comissão e aprovar ajuste"
        elif abs(diff_taxa) > 0.05:
            status_auditoria = "🚨 Alerta: Divergência de Tarifa"
            explicacao = (
                f"Match semântico ({score_semantico:.0%}), porém o gateway cobrou R$ {row_gtw['mdr_fee']:.2f} "
                f"de taxa contra R$ {row_int['taxa_gateway_esperada']:.2f} contratados (diferença de R$ {diff_taxa:.2f})."
            )
            acao_recomendada = "Abrir contestação de tarifa com adquirente"
        else:
            status_auditoria = "⚠️ Revisão Humana: Baixa Confiança"
            explicacao = f"Similaridade semântica abaixo do limiar ({score_semantico:.0%}) ou divergência não mapeada."
            acao_recomendada = "Conferência manual pelo analista"

        resultados.append({
            "ID YouShop": row_int["id_venda"],
            "ID Gateway": row_gtw["tx_gateway_id"],
            "Produtor / Produto": f"{row_int['produtor']} — {row_int['produto']}",
            "Creator": row_int["creator"],
            "Confiança IA": f"{score_semantico:.0%}",
            "Líquido Esperado (R$)": row_int["valor_liquido_esperado"],
            "Líquido Gateway (R$)": row_gtw["net_settled"],
            "Diferença (R$)": diff_liquido,
            "Status Auditoria": status_auditoria,
            "Diagnóstico Explicável (IA)": explicacao,
            "Ação Recomendada": acao_recomendada
        })

    return pd.DataFrame(resultados)

df_interno, df_gateway = carregar_dados_exemplo()

with st.sidebar:
    st.header("⚙️ Painel de Controle")
    st.markdown("**Arquitetura do Protótipo:**")
    st.info(
        "1. **Camada LGPD:** Anonimização automática de PII.\n"
        "2. **Matching Semântico:** Vetorização TF-IDF / Cosseno (simulando `pgVector`).\n"
        "3. **Motor Determinístico:** Cálculos exatos em Python/SQL (zero alucinação).\n"
        "4. **Human-in-the-Loop:** Aprovação auditável."
    )
    usar_upload = st.checkbox("Simular upload de CSV customizado", value=False)
    if usar_upload:
        st.file_uploader("Subir extrato bruto do Gateway (.csv)", type=["csv"])
        st.caption("Usando base de demonstração padrão enquanto nenhum arquivo é enviado.")

tab1, tab2, tab3 = st.tabs([
    "🚀 1. Conciliação & Auditoria (IA)",
    "📂 2. Fontes Brutas Heterogêneas",
    "🛡️ 3. Governança & Trilha de Auditoria"
])

with tab1:
    df_resultado = executar_conciliacao_hibrida(df_interno, df_gateway)

    # KPIs no topo
    total_tx = len(df_resultado)
    auto_ok = len(df_resultado[df_resultado["Status Auditoria"].str.contains("Conciliado")])
    revisao = total_tx - auto_ok
    economia_tempo = round((auto_ok / total_tx) * 100)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Transações Processadas", f"{total_tx}")
    col2.metric("Conciliadas Automaticamente", f"{auto_ok}", f"{economia_tempo}% automação")
    col3.metric("Exceções / Divergências", f"{revisao}", "Foco do analista", delta_color="inverse")
    col4.metric("Divergência Financeira Detectada", f"R$ {df_resultado['Diferença (R$)'].abs().sum():.2f}")

    st.subheader("Resultado da Conciliação Semântica")
    st.dataframe(
        df_resultado[[
            "ID YouShop", "ID Gateway", "Produtor / Produto", "Confiança IA",
            "Líquido Esperado (R$)", "Líquido Gateway (R$)", "Diferença (R$)", "Status Auditoria"
        ]],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("🔍 Explicabilidade & Human-in-the-Loop (Trilha de Exceções)")
    excecoes = df_resultado[~df_resultado["Status Auditoria"].str.contains("Conciliado")]

    for idx, exc in excecoes.iterrows():
        with st.expander(f"{exc['Status Auditoria']} | {exc['ID YouShop']} ↔ {exc['ID Gateway']} (Diferença: R$ {exc['Diferença (R$)']:.2f})", expanded=True):
            st.write(f"**Diagnóstico:** {exc['Diagnóstico Explicável (IA)']}")
            st.write(f"**Ação Sugerida:** {exc['Ação Recomendada']}")
            c1, c2 = st.columns([1, 4])
            with c1:
                if st.button("Aprovar Ajuste", key=f"btn_{exc['ID YouShop']}"):
                    st.success(f"Ajuste da transação {exc['ID YouShop']} registrado no log de auditoria!")

with tab2:
    st.subheader("Comparação de Esquemas Heterogêneos (O Problema da Controladoria)")
    st.write("Observe como as colunas e nomenclaturas vêm completamente diferentes entre o sistema interno e o gateway:")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Fonte A: Banco Interno YouShop (`vendas_internas`)**")
        st.dataframe(df_interno, use_container_width=True, hide_index=True)
    with col_b:
        st.markdown("**Fonte B: Extrato Bruto Adquirente (`extrato_gateway.csv`)**")
        st.dataframe(df_gateway, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Guardrails Éticos e Arquitetura de Produção")
    st.markdown("""
    * **Regra de Ouro (Zero Alucinação Matemática):** Modelos de IA nunca somam, subtraem ou alteram saldos. Toda operação aritmética roda em código determinístico auditável (Python / PostgreSQL).
    * **Privacidade e LGPD:** Dados pessoais sensíveis (CPF, CNPJ, e-mails de compradores e creators) são mascarados localmente antes de qualquer vetorização ou chamada de modelo.
    * **Rastreabilidade Total:** Cada vínculo sugerido registra o *score* de similaridade semântica e exige confirmação humana (*Human-in-the-Loop*) sempre que há estorno, chargeback ou divergência de tarifa.
    * **Escalabilidade para Produção:** Este MVP utiliza vetorização TF-IDF em memória para demonstração leve, mas a arquitetura final acopla embeddings densos diretamente no **PostgreSQL com `pgVector`**.
    """)