# CASE 5 — Como usar históricos de avaliações e preferências para recomendar filmes com Deep Learning

## 1. O problema e os dados

A plataforma quer recomendações personalizadas para aumentar o engajamento. A matéria-prima são as **avaliações históricas**: quem deu qual nota para qual filme e quando. Foi usado o MovieLens *ml-latest-small*: 100.836 notas de 610 usuários sobre 9.742 filmes, com gêneros e o identificador do filme no TMDB. O Netflix Prize foi descartado: é muito maior, não tem gênero e tem restrições de licença e privacidade.

A matriz usuário × filme tem só **1,7% das células preenchidas**. Dois usuários quase nunca têm filmes em comum, então medir semelhança direto pelas notas é pouco confiável. Esse é o motivo central para usar **embeddings**.

## 2. Duas fontes de sinal

| Abordagem | O que usa | Força | Fraqueza |
|---|---|---|---|
| Por conteúdo | atributos do filme (gêneros) | fácil de explicar; funciona para filme sem nota | bolha de filtro: só recomenda "mais do mesmo" |
| Colaborativa | o padrão de notas de todos os usuários | descoberta: acha relações que os atributos não mostram | não explica bem; não sabe nada de filme sem nota |

A solução proposta é **híbrida**: combina as duas.

## 3. O modelo: de fatoração de matrizes a Neural Collaborative Filtering

**Embeddings.** Cada usuário e cada filme vira um vetor de 32 números. Os vetores começam aleatórios e são ajustados por descida de gradiente para que a afinidade calculada entre usuário e filme se aproxime da nota real, repetindo isso para as ~100 mil notas. A informação do vetor vem das notas que o filme recebeu e de quem as deu. Ninguém disse ao modelo que *Matrix* é ficção científica: ele aprende isso porque as mesmas pessoas avaliam *Matrix* e *Blade Runner* de forma parecida. Os embeddings conectam usuários por cadeias de filmes, sem precisar de filme em comum, e é assim que contornam a esparsidade.

**Dois modelos, treinados em PyTorch:**
- **MF (fatoração de matrizes):** `nota ≈ usuário · filme + viés_usuário + viés_filme + média`.
- **NCF híbrido** (He et al., 2017): concatena o embedding do usuário, o embedding do filme e uma projeção do vetor de gêneros, e passa tudo por camadas densas (64 → 32 → 1, ReLU, dropout). As camadas densas podem aprender interações não lineares, e os gêneros tornam o modelo híbrido. Um filme novo, sem nenhuma nota, ainda tem gêneros desde o primeiro dia, então o modelo consegue prever algo para ele (cold start de item).

**Honestidade intelectual:** Rendle et al. (2020) mostraram que um produto escalar bem ajustado muitas vezes empata com a camada densa. Por isso o MF foi treinado como linha de base, e não só o NCF.

## 4. Avaliação

- **Protocolo:** divisão **temporal por usuário**. Os 20% mais recentes das notas de cada usuário ficam no teste e nunca são usados no treino. Uma divisão aleatória deixaria o modelo "ver o futuro". Dentro do treino, 10% servem de validação para o *early stopping*.
- **Duas perguntas diferentes:** o modelo erra pouco a nota (RMSE/MAE)? E ordena bem o topo (Precision@10 e Recall@10, com nota ≥ 4 como relevante)?

| Modelo | RMSE | Precision@10 |
|---|---|---|
| Média global | 1,069 | — |
| Popularidade | — | 0,056 |
| MF | 0,924 | 0,049 |
| NCF híbrido | **0,897** | 0,019 |

O NCF é o melhor previsor de nota, mas não o melhor para ordenar. Errar pouco a nota não garante um bom topo: o modelo tende a promover filmes obscuros com poucas notas altas. A popularidade é uma linha de base forte no MovieLens, porque a métrica offline não premia descoberta.

## 5. Da previsão à recomendação: o modelo pontua, o app decide

O usuário da aplicação é **novo**: não existe no treino e não tem vetor. Mas os filmes que ele escolhe têm vetores treinados, e é isso que se usa:

1. **Recebe as preferências:** na chegada, o usuário clica em pelo menos 3 pôsteres de filmes de que gosta. A grade mostra os mais bem avaliados pela média bayesiana, para que um filme com uma única nota 5 não apareça, e há uma busca para o resto do catálogo.
2. **Pontua cada filme do catálogo:**
   - *colaborativa:* cosseno médio entre o embedding do filme e os dos filmes do perfil;
   - *conteúdo:* cosseno entre o perfil de gêneros e os gêneros do filme;
   - `score = α · colaborativa + (1 − α) · conteúdo`, com cada parte normalizada para 0–1, porque as escalas são diferentes.
3. **Decide:** remove os filmes do perfil, os já marcados e os que têm menos de 20 notas (embedding pouco confiável), ordena e pega o top-N.
4. **Explica (critérios):** a melhor aposta vem em destaque, e as demais são agrupadas pelo filme do perfil mais parecido ("Porque você curtiu X"), de modo que o motivo vira a estrutura da tela. As parcelas do score, o α e as métricas ficam numa página separada, os Bastidores, para o avaliador.
5. **Aprende com o uso:** depois da chegada, cada filme recomendado pode receber uma nota de 1 a 5 estrelas ("Já assisti"). A nota vira peso no perfil (nota − 3):
   - os escolhidos na chegada valem 1, como um 4 implícito;
   - 4 ou 5 entram no gosto e puxam os parecidos;
   - 3 é neutra;
   - 1 ou 2 empurram os parecidos para longe.

   A média dos cossenos e o perfil de gêneros passam a ser ponderados, e o motivo exibido só cita filmes com nota alta ("Porque você deu 5 estrelas para X").

**Escolhas validadas com dados.** A estratégia foi avaliada simulando usuários novos: as 5 notas boas mais recentes de cada usuário viram as "escolhas", e o top-10 é comparado com o que ele avaliou bem depois.
- **De onde vêm os embeddings:** com os do MF, P@10 = 0,038; com os do NCF, 0,026. No MF a afinidade é o próprio produto escalar, então o cosseno tem significado geométrico; no NCF os vetores passam por camadas densas e isso não é garantido. Por isso o app mede semelhança com os embeddings do MF, e o NCF fica como previsor de nota.
- **O α:** P@10 vai de 0,022 (só gênero) até 0,038 (α = 0,7) e cai para 0,032 (só colaborativa). A curva tem forma de U invertido: o híbrido supera cada abordagem sozinha. O α continua sendo uma escolha de engenharia, ajustável no laboratório dos Bastidores (o usuário final não vê o α).
- **Precisão não é tudo.** A popularidade tem P@10 maior (0,050), mas cobre só **5,9%** do catálogo, com novidade de 2,05: são os mesmos ~75 sucessos para todo mundo. O híbrido com α = 0,7 cobre **84%** do catálogo elegível, com novidade de 3,69, ou seja, filmes que em média um em cada 13 usuários viu, contra um em cada 4 na popularidade. A métrica offline não premia descoberta: o usuário só pode "acertar" o que de fato viu.

Exemplo real (Matrix, Star Wars IV e Blade Runner):
- **α = 0:** recomenda só filmes Action|Sci-Fi|Thriller. É a bolha.
- **α = 0,7:** recomenda Star Wars V e VI, O Exterminador do Futuro, Mad Max 2 e Aliens.
- **α = 1:** aparecem *Glory*, *Nascido para Matar* e *Ghost in the Shell*, filmes sem gênero em comum com os escolhidos, que vêm só do padrão de notas.

## 6. Como saber se o modelo aumenta o engajamento

Nenhuma métrica offline responde a isso: elas medem se o modelo acerta o que o usuário **já viu**, e engajamento é comportamento futuro diante de recomendações que mudam esse comportamento. A aplicação já tem a medição pronta; falta apenas ter usuários reais.

- **Eventos:** cada filme exibido gera uma *impressão* (filme e posição na lista), e cada card tem três ações:
  - **Quero ver**: interesse, a métrica principal. O filme vai para a Minha lista;
  - **Já assisti**, com nota de 1 a 5 estrelas: indica que a recomendação era óbvia, e a nota realimenta o perfil;
  - **Não tenho interesse**: rejeição.
- **Teste A/B:** cada usuário é sorteado, sempre para o mesmo grupo, entre **controle** (popularidade, o que existe sem o modelo) e **tratamento** (modelo híbrido). Durante o experimento, o usuário não pode mexer no α, para não contaminar os grupos.
- **Análise** (seção "Funciona com pessoas?" dos Bastidores):
  - taxa de "Quero ver" por impressão em cada grupo, com teste z de duas proporções;
  - métricas de guarda: "Já assisti" e "Não tenho interesse";
  - viés de posição, exibido só a partir de 1.000 impressões, para que um único clique não vire "50%";
  - um veredito explícito, inclusive "inconclusivo", com o tamanho de amostra que falta. Por exemplo, detectar um aumento de 10% sobre uma taxa-base de 5% exige ~31 mil impressões por grupo.
- **Em produção:** rodar pelo menos 1 a 2 semanas, para cobrir dias úteis e fins de semana e descontar o efeito novidade. Acrescentar retenção (o usuário volta em 7 ou 30 dias?) e taxa de conclusão (assistiu de fato?), que dependem de login e de integração com o player. *Interleaving* é uma alternativa mais barata para comparar dois modelos com pouco tráfego.

## 7. Limitações e próximos passos

- **Cold start do usuário:** com 3 a 5 escolhas, o sinal é pequeno. As estrelas do "Já assisti" melhoram o perfil com o uso, inclusive com sinal negativo. Próximos passos:
  - *fold-in*, que treina um vetor para o usuário a partir das escolhas;
  - medir offline se o sinal negativo melhora a precisão, usando as notas reais do histórico como pesos na simulação.
- **Títulos:** a busca usa os títulos em inglês do MovieLens. O resto da interface usa os títulos em português do TMDB.
- **Explicabilidade:** a parte colaborativa só diz "parecido com X"; as dimensões do embedding não têm nome.
- **Viés de popularidade:** um termo de popularidade no score poderia recuperar parte da precisão sem perder a cobertura. O peso desse termo deve ser decidido no teste A/B, não offline.
- **Escala:** para catálogos grandes, busca aproximada de vizinhos (ANN) sobre os embeddings e re-treino periódico.
