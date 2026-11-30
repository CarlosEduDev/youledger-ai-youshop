# 📊 YouLedger AI — Conciliação Semântica & Auditoria Financeira

> **Protótipo desenvolvido para o Desafio de Inovação**  
> **Foco:** Gestão e Finanças (Controladoria)

---

## 🎯 Sobre o Projeto

O **YouLedger AI** é uma proposta de arquitetura híbrida criada para resolver um dos principais gargalos operacionais da **Controladoria**: a conciliação manual de transações financeiras provenientes de múltiplas fontes heterogêneas (banco interno da plataforma, gateways de pagamento, adquirentes, splits de *creators*, repasses a produtores, estornos e *chargebacks*).

Em vez de depender de regras rígidas (`if/else` ou chaves primárias idênticas) que falham sempre que um parceiro altera o formato de um extrato, o sistema combina **Matching Semântico** com **Validação Matemática Determinística**, isolando automaticamente apenas as exceções que exigem revisão humana.

---

## 🧠 Arquitetura da Solução (4 Camadas)

1. **Camada de Privacidade & LGPD (`anonimizar_pii`):**  
   Antes de qualquer vetorização ou processamento textual, expressões regulares (*Regex*) mascaram dados pessoais sensíveis (CPF, CNPJ e e-mails) diretamente na origem.
2. **Matching Semântico (`TF-IDF` + Similaridade de Cosseno):**  
   Normaliza e vetoriza descrições textuais não padronizadas de extratos externos para vinculá-las às transações internas correspondentes — simulando em memória a busca vetorial nativa com **PostgreSQL + `pgVector`** projetada para produção.
3. **Motor Contábil Determinístico (Zero Alucinação):**  
   **Modelos de IA nunca somam, subtraem ou alteram valores financeiros.** Toda verificação de taxas (`MDR`), splits de comissão e saldos líquidos é executada por regras aritméticas exatas em Python/SQL.
4. **Explicabilidade & *Human-in-the-Loop*:**  
   Transações conciliadas ao centavo são fechadas automaticamente. Divergências (estornos parciais, *chargebacks* ou cobranças de tarifa acima do contrato) geram diagnósticos explicáveis em linguagem natural e aguardam aprovação auditável do analista.

---

## 🛠️ Tecnologias Utilizadas

* **Linguagem:** Python 3.10+
* **Interface Interativa:** Streamlit
* **Processamento de Dados:** Pandas, NumPy
* **Vetorização & Similaridade Semântica:** Scikit-Learn (`TfidfVectorizer`, `cosine_similarity`)
* **Arquitetura-Alvo de Produção:** PostgreSQL, `pgVector`, FastAPI / MCP (Model Context Protocol), Docker

---

## 🚀 Como Executar Localmente

1. **Clone o repositório:**
   ```bash
   git clone [https://github.com/CarlosEduDev/youledger-ai-youshop.git](https://github.com/CarlosEduDev/youledger-ai-youshop.git)
   cd youledger-ai-youshop

2. **Crie e ative um ambiente virtual:**
    ```bash
   python3 -m venv .venv
3. **Instale as dependências:**
    ```bash
    pip install -r requirements.txt
4. **Inicie a aplicação:**
    ```bash
    streamlit run app.py

