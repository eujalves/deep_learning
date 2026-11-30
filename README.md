# CASE 5 — Sistema de Recomendação de Filmes

Recomendador híbrido (colaborativo + conteúdo) treinado no MovieLens com PyTorch e exposto numa interface Streamlit. O usuário escolhe filmes de que gosta, o app recomenda outros e mostra os critérios de cada recomendação.

- Enunciado: [case5.md](case5.md)
- Resumo do sistema em linguagem simples: [resumo.md](resumo.md)
- Resposta escrita à pergunta do case: [docs/resposta_case.md](docs/resposta_case.md)
- Desafios e decisões de projeto: [decisoes.md](decisoes.md)
- Anotações conceituais de partida: [notas.md](notas.md)

## Como rodar

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .

python -m recsys.train                 # baixa o ml-latest-small, treina, avalia e salva em models/ (~35 s na CPU)
streamlit run app/streamlit_app.py     # abre a interface no navegador
pytest                                 # testes (o teste do app exige o treino feito)
$env:RECSYS_E2E = "1"; pytest tests/test_e2e.py   # opcional: cliques reais de mouse no Chrome
```

**Pôsteres, títulos e sinopses em português (opcional):** salve a chave do TMDB em `.streamlit/secrets.toml` (`TMDB_API_KEY = "..."`, arquivo fora do git) ou na variável de ambiente `TMDB_API_KEY`. Aceita a API Key v3 ou o Read Access Token v4. Sem a chave, o app funciona igual, com o título do MovieLens e um cartaz tipográfico. Os metadados ficam em cache em `data/tmdb_cache.json`.

**Duas páginas:**
- **Descobrir** (usuário final). A chegada é uma grade de pôsteres: a pessoa escolhe 3 ou mais filmes. Em seguida vêm a melhor aposta e grupos "Porque você curtiu X".
  - "Quero ver" salva o filme na Minha lista.
  - "⋯" abre "Já assisti", com nota de 1 a 5 estrelas (peso = nota − 3). Com 4 ou 5, o filme entra no gosto e a lista se refaz. Com 3, nada muda. Com 1 ou 2, os filmes parecidos passam a aparecer menos; dá para desfazer em "Adicionar".
  - "⋯" também tem "Não tenho interesse", que tira o filme da lista.
- **Bastidores** (avaliador). Mostra como o modelo decide, um laboratório do α com a curva Precision@10 × α, as métricas offline com veredito e o engajamento (A/B).

**Teste A/B:** os cliques e as impressões ficam em `data/events.db`. Para ligar o teste (controle = popularidade, tratamento = modelo), defina `$env:RECSYS_AB = "1"` antes do `streamlit run`. Cada usuário é identificado pelo parâmetro `?uid=` da URL e cai sempre no mesmo grupo.

**Identidade visual ("Sala escura"):** o tema fica em `.streamlit/config.toml`, e o CSS, os ícones e os componentes ficam em `app/ui.py`.

| Peça | Regra |
|---|---|
| Paleta | fundo `#121519`, superfície `#1a1f25`, fio `#2a313a`, texto `#ece8e1` / `#a7adb5` / `#7d848d` |
| Acento | âmbar `#f2b544`, **só** para ação principal, nota (estrela) e item escolhido |
| Fonte | Instrument Sans, pesos 400 e 600; tamanhos 12 / 14 / 16 / 20 / 28 / 40 |
| Superfície | uma só (superfície + fio de 1 px), sem sombra; só os pôsteres têm sombra curta |
| Acabamento | backdrop do filme atrás da melhor aposta, com degradê que protege o texto |
| Ícones | SVG próprios aplicados como máscara CSS (o `st.html` remove `<svg>` embutido) |
| Espaço | escala 4 / 8 / 12 / 16 / 24 / 32 / 48 / 64 |

Opções do treino: `--split temporal|random`, `--epochs N`, `--seed S`, `--emb-source mf|ncf`.

## Estrutura

```
src/recsys/
  config.py        caminhos, hiperparâmetros, valores padrão (α = 0,7, mínimo de 20 notas)
  data.py          download, IDs contíguos, multi-hot de gêneros, ano, estatísticas e média bayesiana
  split.py         divisão treino/teste por usuário (temporal ou aleatória)
  model.py         MFBaseline (produto escalar + vieses) e HybridNCF (embeddings + gêneros -> MLP)
  evaluate.py      RMSE/MAE, Precision/Recall@K, avaliação da estratégia do app (usuário novo)
  train.py         CLI de treino e avaliação; gera os artefatos em models/
  recommender.py   cold start: score = α·cosseno(embeddings) + (1−α)·cosseno(gêneros), com peso por nota
                   (nota − 3), filtros e explicação
  engagement.py    eventos (impressões e feedback), sorteio do A/B, taxas, teste z, tamanho de amostra
  tmdb.py          TMDB (opcional): títulos/sinopses pt-BR, pôster e backdrop, com cache em disco
app/
  streamlit_app.py entrada: tema, sessão e navegação (Descobrir / Bastidores)
  common.py        recursos compartilhados, estado da sessão, callbacks de feedback, agrupamento por motivo
  ui.py            identidade visual: CSS, ícones SVG próprios e componentes em HTML
  views/           descobrir.py (usuário final) e bastidores.py (avaliador)
tests/             dados, recomendador, engajamento, interface (AppTest) e ponta a ponta com cliques reais (e2e/)
```

## Resultados (split temporal, conjunto de teste)

Protocolo A: cada modelo ordena o catálogo inteiro pela nota prevista.

| Modelo | RMSE | MAE | Precision@10 |
|---|---|---|---|
| Média global | 1,069 | 0,837 | — |
| Popularidade | — | — | 0,056 |
| MFBaseline | 0,924 | 0,712 | 0,049 |
| HybridNCF | **0,897** | **0,689** | 0,019 |

Protocolo B: a estratégia do app, simulando um usuário novo cujas 5 notas boas mais recentes viram as escolhas (embeddings do MF). A popularidade aparece com 0,050 aqui e 0,056 acima porque os protocolos são diferentes.

| Estratégia | Precision@10 | Cobertura | Novidade |
|---|---|---|---|
| Popularidade | **0,050** | 5,9% | 2,05 |
| α = 0 (só gênero) | 0,022 | 72,1% | 3,85 |
| α = 0,5 | 0,034 | 84,0% | 3,74 |
| **α = 0,7** | 0,038 | 84,2% | 3,69 |
| α = 1 (só colaborativa) | 0,032 | 83,9% | 3,62 |

O que esses números mostram está em [decisoes.md](decisoes.md):
- o NCF prevê melhor a nota, e os embeddings do MF medem melhor a semelhança entre filmes;
- o híbrido supera cada parte sozinha;
- a popularidade ganha em precisão offline, mas recomenda os mesmos poucos filmes para todo mundo.

Se isso aumenta ou não o engajamento, só os usuários respondem. Para isso existem o teste A/B e a seção "Funciona com pessoas?" dos Bastidores.

Cobertura é a fração do catálogo elegível que aparece em alguma recomendação. Novidade é −log₂ da fração de usuários que avaliaram o filme: quanto maior, menos óbvio.
