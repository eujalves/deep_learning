# Roteiro — Sistema de Recomendação de Filmes: aumentando o engajamento através de Deep Learning

Roteiro de fala para os 12 slides de [Deep_Learning_Movie_Recommendations.pdf](../Deep_Learning_Movie_Recommendations.pdf). Em cada slide, os pontos são numerados (2.a, 2.b…). Cada ponto abre com a posição direta e depois justifica com a decisão de projeto, o código ou o número que a sustenta. Onde a imagem do slide promete mais do que o projeto entrega, o roteiro diz isso em voz alta: é melhor o avaliador ouvir de nós do que descobrir sozinho.

---

## Slide 1 — Sistema de Recomendação de Filmes

**1.a: Do que trata a apresentação?**
Da resposta ao CASE 5: como usar o histórico de avaliações e as preferências do usuário para construir um recomendador baseado em Deep Learning, e de uma aplicação que recebe preferências, gera recomendações, exibe os filmes e apresenta os critérios. O sistema foi treinado em PyTorch sobre o MovieLens e exposto numa interface em Streamlit.

**1.b: Qual é a tese?**
Que recomendar bem exige três coisas que nenhum modelo resolve sozinho: um modelo que aprenda o gosto coletivo a partir das notas, um aplicativo que transforme a pontuação em uma lista útil e explicável, e uma forma de medir se isso de fato aumenta o engajamento. A apresentação segue essa ordem.

---

## Slide 2 — O Paradoxo da Escolha e a Fuga do Usuário

**2.a: Qual é o problema de negócio?**
O usuário que não acha o que assistir vai embora. Um catálogo grande sem personalização obriga a pessoa a procurar, e quanto mais tempo ela procura, menor o engajamento, até o ponto de abandono (*churn*). O MovieLens usado no projeto já tem 9.742 filmes; ninguém percorre isso por conta própria.

**2.b: A curva do slide é um dado medido?**
Não. Ela ilustra a hipótese de negócio (engajamento cai com o tempo de busca), não um resultado deste projeto. O que o projeto oferece é a forma de testar essa hipótese, com o teste A/B do slide 12. Convém dizer isso, porque o resto da apresentação separa o que foi medido do que foi suposto.

**2.c: Por que isso pede um modelo e não só uma lista de mais vistos?**
Porque a lista de mais vistos é igual para todo mundo. Ela reduz a busca, mas não personaliza: medido no projeto, o recomendador por popularidade cobre só **5,9%** do catálogo, os mesmos ~75 sucessos para qualquer pessoa. Personalizar é mostrar a cada um o pedaço do catálogo que ele não acharia sozinho.

---

## Slide 3 — A Transição para Deep Learning

**3.a: A tabela do slide está correta?**
Em parte. Ela compara a filtragem colaborativa tradicional com Deep Learning em três critérios, e o projeto confirma um, matiza outro e não testou o terceiro.
- **Relações complexas:** a rede de fato pode capturar interações não lineares ("gosto de Star Wars, mas só dos com a Padmé"), que um produto escalar não captura. Mas Rendle et al. (2020) mostraram que um produto escalar bem ajustado muitas vezes empata ou supera a camada densa ao prever notas. "Rede mais profunda" não é automaticamente melhor.
- **Cold start:** é aqui que a rede ganha com clareza. Ela aceita metadados (no projeto, os gêneros), que existem desde o primeiro dia do filme, enquanto a fatoração pura só conhece IDs.
- **Escalabilidade:** não foi testada. O dataset é pequeno de propósito (CPU, ~35 s de treino), então o projeto não sustenta nem desmente essa linha.

**3.b: Como o projeto lidou com essa dúvida?**
Treinando os dois e comparando, por honestidade intelectual. A fatoração de matrizes (MF) foi treinada como linha de base, e não só o NCF. Sem a linha de base, qualquer número da rede pareceria bom.

**3.c: E quem ganhou?**
Depende da pergunta, e esse é um dos achados do case. O NCF prevê melhor a nota (RMSE 0,897 contra 0,924 do MF), mas ordena pior o topo da lista (Precision@10 de 0,019 contra 0,049). Os detalhes vêm nos slides 6 e 9.

**3.d: Quais são as duas fontes de sinal que o sistema combina?**
- **Por conteúdo:** usa atributos do filme (gêneros). É fácil de explicar e funciona para filme sem nota, mas cai na bolha de filtro: só recomenda mais do mesmo.
- **Colaborativa:** usa o padrão de notas de todos os usuários e não sabe nada sobre o filme. Traz descoberta, mas explica mal ("usuários parecidos gostaram") e não sabe nada de um filme que ninguém avaliou.

A solução é **híbrida**: o conteúdo ancora e explica, o padrão de notas fura a bolha.

---

## Slide 4 — O Combustível do Modelo: Datasets Padrão-Ouro

**4.a: Qual dataset foi usado?**
O MovieLens *ml-latest-small*: 100.836 notas de 610 usuários sobre 9.742 filmes, com gêneros e o identificador do filme no TMDB. Foi escolhido por exclusão:
- o *ml-100k* só tem filmes até 1998, e o usuário do app não reconheceria o que está escolhendo;
- o *ml-1m* é pesado para treinar sem GPU, sem ganho para o argumento;
- o *ml-latest-small* tem títulos recentes, gêneros e a mesma esparsidade dos maiores.

**4.b: O Netflix Prize foi usado?**
Não. O slide o apresenta como validação em escala global, mas ele ficou de fora: é muito maior do que a CPU disponível comporta, não tem gêneros (o que inviabilizaria a parte de conteúdo) e tem restrições de licença e privacidade. Fica citado só como referência. Da mesma forma, o MovieLens tem tags de usuários, mas o projeto usa apenas os gêneros.

**4.c: Qual é a principal dificuldade dos dados?**
A esparsidade. Só **1,7%** da matriz usuário × filme está preenchida. Dois usuários quase nunca têm filmes em comum, e uma semelhança calculada com duas ou três notas compartilhadas não é confiável. É esse o motivo central para usar embeddings (slide 5).

**4.d: Os dados precisaram de tratamento?**
Sim, quatro, pequenos, mas que quebrariam o modelo se ignorados ([data.py](../src/recsys/data.py)):
- os IDs do MovieLens não são contíguos, e `nn.Embedding` exige índices de 0 a N−1, então foi criado um mapeamento salvo junto com o modelo;
- os gêneros viram um vetor *multi-hot*, e "(no genres listed)" vira vetor zerado;
- o ano vem dentro do título ("Matrix, The (1999)") e é extraído por regex;
- o `links.csv` já traz o `tmdbId`, o que permitiu buscar pôster, sinopse e título em português sem casar por nome, o que erraria com remakes e homônimos.

---

## Slide 5 — Arquitetura Neural: Transformando Preferências em Vetores

**5.a: O que é um embedding?**
É um vetor de 32 números para cada usuário e para cada filme. Os vetores começam aleatórios. Se Ana deu 5 para Matrix, o treino ajusta o vetor da Ana e o de Matrix para que a afinidade calculada entre eles fique mais perto de 5, e isso se repete para as ~100 mil notas ao mesmo tempo, por descida de gradiente (Adam, perda MSE, em [train.py](../src/recsys/train.py)).

**5.b: De onde vem a informação do embedding?**
Das notas que o filme recebeu e de quem as deu, não do ajuste em si, que é só o processo. Ninguém disse ao modelo que Matrix é ficção científica: ele aprende isso porque as mesmas pessoas avaliam Matrix e Blade Runner de forma parecida.

**5.c: Como o embedding resolve a esparsidade?**
Conectando usuários por cadeias, sem exigir filme em comum: Ana → Matrix → quem viu Matrix e Blade Runner → Blade Runner → Bruno. Ana e Bruno nunca avaliaram o mesmo filme, mas ficam próximos no espaço dos vetores.

**5.d: A arquitetura do projeto é a do slide?**
Quase. O slide mostra User ID e Movie ID entrando em embeddings, concatenados e passados por um MLP, que é o NCF de He et al. (2017). O projeto acrescenta uma terceira entrada: o vetor de gêneros, projetado para 16 dimensões. A entrada do MLP tem 32 + 32 + 16 = 80 números, e as camadas são 64 → 32 → 1, com ReLU e dropout de 0,2 ([model.py](../src/recsys/model.py)).

**5.e: Por que acrescentar os gêneros?**
Por causa do cold start de item. Um filme recém-lançado não tem nenhuma nota, então o embedding dele é aleatório (e um ID novo nem existe na tabela de embeddings). Os gêneros, porém, existem desde o primeiro dia, e dão à rede uma base para prever algo razoável. É isso que torna o modelo híbrido.

**5.f: As dimensões do embedding significam algo?**
Costumam capturar fatores latentes (o quanto o filme é romântico, sombrio, cult), mas ninguém dá nome a elas. Chamar a dimensão 7 de "romance" seria inferência nossa, por isso o projeto não interpreta as dimensões em nenhum lugar da interface.

**5.g: Como o overfitting foi controlado?**
Com três escolhas: dimensão 32 (num dataset pequeno, dimensão grande decora), dropout nas camadas densas e *early stopping* pela validação (paciência de 4 épocas, guardando o melhor estado). A seed é fixa (42), para que o resultado seja reprodutível na apresentação.

---

## Slide 6 — A Matemática da Predição

**6.a: O que a fórmula diz?**
Que a nota prevista do usuário *u* para o filme *i*, ŷ<sub>ui</sub>, é uma função do vetor do usuário (P<sub>u</sub>) e do vetor do filme (Q<sub>i</sub>), com parâmetros Θ aprendidos no treino. No projeto, ŷ é a **nota estimada** de 0,5 a 5, não uma probabilidade de engajamento, porque o MovieLens traz notas explícitas, e não cliques.

**6.b: Qual é o f de cada modelo?**
A fórmula é a mesma para os dois modelos treinados; muda só o f.
- **MF:** f é o produto escalar mais vieses: `ŷ = P_u · Q_i + b_u + b_i + μ`. O produto escalar multiplica posição por posição e soma, e mede o quanto os dois vetores apontam na mesma direção. Os vieses capturam o usuário que dá nota alta para tudo e o filme que todo mundo avalia bem.
- **NCF híbrido:** f é o MLP sobre a concatenação `[P_u, Q_i, ReLU(W·gêneros)]`, somado à média global. Θ são os pesos das camadas densas.

**6.c: Como se sabe se a predição é boa?**
Separando parte das notas para teste e comparando nota prevista com nota real. A divisão é **temporal por usuário**: os 20% mais recentes das notas de cada usuário vão para o teste e nunca são vistos no treino ([split.py](../src/recsys/split.py)). A divisão aleatória deixaria o modelo "ver o futuro" (treinar com uma nota de 2019 e testar com uma de 2015) e inflaria a métrica; ela continua disponível atrás da flag `--split random`, para comparação.

**6.d: Basta medir o erro da nota?**
Não. O RMSE mede o erro na escala das notas, mas a aplicação entrega uma **lista**. Por isso a avaliação faz duas perguntas: erra pouco a nota (RMSE, MAE)? E ordena bem o topo (Precision@10 e Recall@10, com nota ≥ 4 como relevante)?

| Modelo | RMSE | Precision@10 |
|---|---|---|
| Média global | 1,069 | — |
| Popularidade | — | 0,056 |
| MF | 0,924 | 0,049 |
| NCF híbrido | **0,897** | 0,019 |

O NCF é o melhor previsor de nota e o pior para ordenar. Sem filtro, o P@10 dele caía para ~0,001, porque punha no topo filmes obscuros com poucas notas altas; com o mesmo filtro de mínimo de notas que o app usa, sobe para 0,019. Errar pouco a nota não garante um bom topo (Cremonesi et al., 2010).

---

## Slide 7 — O Ciclo da Aplicação em 4 Pilares

**7.a: Quais são os pilares?**
São exatamente os quatro requisitos do case: receber preferências, gerar recomendações, exibir filmes sugeridos e apresentar critérios. Os slides 8 a 11 tratam de um cada.

**7.b: Qual é o princípio que liga os quatro?**
O modelo pontua, o app decide. O modelo dá uma nota ou uma similaridade para cada filme; o app é quem remove os vistos, aplica filtros, ordena, corta o top-N e explica. O pipeline é: preferências → pontuar → remover vistos → ordenar → top-N → explicar.

**7.c: Qual é o problema que atravessa o ciclo?**
O usuário da aplicação é novo: não existe no treino e não tem vetor P<sub>u</sub>. A fórmula do slide 6 não se aplica direto a ele. O slide 8 mostra como isso foi contornado.

---

## Slide 8 — Etapa 1: Captura de Preferências

**8.a: Como o app recebe as preferências?**
Por uma grade de pôsteres para clicar (mínimo de 3), com busca para o resto do catálogo, e não por chips de gênero como no slide. Um dropdown de nomes exige lembrar, e reconhecer é mais fácil que lembrar (heurística nº 6 de Nielsen). A grade mostra os filmes mais bem avaliados pela média bayesiana, `(n · média + m · μ) / (n + m)` com m = 20, para que um filme com uma única nota 5 não apareça.

**8.b: O app atualiza o vetor do usuário (P<sub>u</sub>), como diz o slide?**
Não, e essa foi uma decisão deliberada. O usuário não tem vetor, mas os filmes que ele escolheu têm, e são vetores treinados e ricos. O app usa esses vetores em vez de criar um P<sub>u</sub>. Foram consideradas três estratégias:
- **A. Similaridade item-item (adotada):** o cosseno entre o embedding de cada filme do catálogo e os dos filmes escolhidos. É colaborativa, porque usa o que o modelo aprendeu das notas de todos.
- **B. Fold-in (descartada):** criar um P<sub>u</sub>, congelar o modelo e treinar só esse vetor com as escolhas. É o que o slide sugere e é mais fiel ao modelo, mas treina a cada clique, é mais lento e exige mais código. Fica como melhoria futura.
- **C. Perfil de gêneros (adotada):** soma os gêneros dos escolhidos (3× Sci-Fi, 2× Ação) e pontua o catálogo pelo cosseno com esse perfil. É conteúdo e é fácil de explicar.

**8.c: O app captura sinais implícitos (tempo assistido, buscas)?**
Não. Esses sinais pedem um player e um histórico de navegação que o projeto não tem. O que o app captura são sinais **explícitos**, depois da chegada: "Quero ver", "Não tenho interesse" e "Já assisti" com nota de 1 a 5 estrelas. A nota vira peso no perfil, `peso = nota − 3`:
- os escolhidos na chegada valem 1, como um 4 implícito;
- 4 ou 5 entram no gosto e puxam os parecidos;
- 3 é neutra, só sai da lista;
- 1 ou 2 empurram os parecidos para longe.

**8.d: Por que a chegada não pede nota?**
Porque são poucas escolhas e a nota criaria atrito no primeiro contato. Na chegada o perfil é só "gostei"; a intensidade vem depois, com o uso.

---

## Slide 9 — Etapa 2: Motor de Geração e Rankeamento

**9.a: O que é o "radar de afinidade" no projeto?**
É o cosseno no espaço dos embeddings. Os filmes mais próximos dos filmes escolhidos ficam no anel de dentro. O score final combina essa proximidade com a de gêneros ([recommender.py](../src/recsys/recommender.py)):

`score = α · colaborativa + (1 − α) · conteúdo`, com α = 0,7.

Antes de misturar, cada parte é normalizada por min-max sobre os candidatos. Sem isso, o α não significaria nada: o cosseno do embedding fica em [−1, 1] e costuma ser baixo, o de gênero fica em [0, 1], e o gênero dominaria qualquer que fosse o α. Com as notas em estrelas, a colaborativa vira média ponderada (`Σ w·cos / Σ|w|`) e o perfil de gêneros vira soma ponderada; sem notas, o resultado é idêntico.

**9.b: O que o app decide depois de pontuar?**
Quatro regras de produto, que o modelo sozinho não toma:
- remove os filmes escolhidos, senão o topo seria o próprio Matrix;
- remove os já marcados ("Já assisti", "Não tenho interesse");
- exige no mínimo 20 notas, porque um filme com poucas notas tem embedding quase aleatório e aparece com cosseno alto por acaso;
- desempata pela média bayesiana, porque com α = 0 vários filmes têm exatamente o mesmo perfil de gênero e a ordem saía pela ordem do catálogo (Godzilla de 1998 no topo).

**9.c: Os embeddings vêm do modelo neural?**
Não, vêm do MF. Na simulação de usuário novo, os embeddings do MF deram P@10 = 0,038, e os do NCF, 0,026. A razão é geométrica: no MF a afinidade é o próprio produto escalar, então o cosseno entre dois filmes tem significado; no NCF os vetores passam por camadas densas antes de virar nota, e nada obriga filmes parecidos a ficarem próximos. O NCF segue como o melhor previsor de nota. É o argumento de Rendle aplicado: "mais profundo" não é melhor para tudo.

**9.d: Como essa estratégia foi avaliada, se o usuário é novo?**
Simulando usuários novos. Para cada usuário de teste, as 5 notas ≥ 4 mais recentes do treino viram as "escolhas", e o top-10 do recomendador é comparado com o que ele avaliou bem no teste. O recomendador dessa avaliação usa embeddings e estatísticas só do treino, para não vazar informação.

**9.e: O α = 0,7 é chute?**
Não mais. Com os embeddings do MF:

| α | 0 | 0,3 | 0,5 | 0,7 | 0,85 | 1,0 |
|---|---|---|---|---|---|---|
| P@10 | 0,022 | 0,030 | 0,034 | **0,038** | 0,038 | 0,032 |

A curva é um U invertido: o híbrido supera cada parte sozinha, e 0,7 fica no topo. Continua sendo uma escolha de engenharia, ajustável no laboratório da página Bastidores.

**9.f: Se a popularidade tem precisão maior, por que não usá-la?**
Porque a precisão offline favorece o óbvio: o usuário só pode "acertar" filmes que de fato viu, e os mais vistos são os mais prováveis. Medindo também cobertura (fração do catálogo elegível que aparece em algum top-10) e novidade (−log₂ da fração de usuários que avaliaram o filme):

| Estratégia | P@10 | Cobertura | Novidade |
|---|---|---|---|
| Popularidade | 0,050 | 5,9% | 2,05 (visto por ~1 em 4) |
| Híbrido α = 0,7 | 0,038 | 84% | 3,69 (visto por ~1 em 13) |

A decisão de verdade entre os dois só sai com usuários (slide 12).

**9.g: Como fica num exemplo real?**
Com Matrix, Star Wars IV e Blade Runner escolhidos:
- **α = 0:** só filmes Action|Sci-Fi|Thriller. É a bolha.
- **α = 0,7:** Star Wars V e VI, O Exterminador do Futuro, Mad Max 2, Aliens.
- **α = 1:** aparecem *Glory*, *Nascido para Matar* e *Ghost in the Shell*, sem gênero em comum com os escolhidos, vindos só do padrão de notas.

---

## Slide 10 — Etapa 3: Exibição de Filmes

**10.a: A tela do app segue a do slide?**
Na estrutura, sim; no "98% Match", não. A tela tem uma melhor aposta em destaque (com o backdrop do filme ao fundo) e, abaixo, grupos "Porque você curtiu X", como o "Porque você assistiu A Origem" do slide. Cada recomendação entra no grupo do filme escolhido mais parecido com ela, de modo que o motivo vira a estrutura da tela e nenhum card precisa repetir texto.

**10.b: Por que não mostrar o percentual de match?**
Porque o score não tem escala absoluta. Ele é normalizado por min-max entre os candidatos da própria lista: o primeiro colocado sempre fica perto de 1, seja ele ótimo ou só o menos ruim. Mostrar "98%" sugeriria uma certeza que o número não tem. Uma versão anterior exibia o score, e ele foi retirado no redesenho.

**10.c: O que mais a tela mostra?**
Título, sinopse, pôster e backdrop em português, vindos do TMDB, com cache em disco. A chave fica em variável de ambiente e nunca vai para o código. Sem ela, o app funciona igual, com o título do MovieLens e um cartaz tipográfico, porque a recomendação não pode depender de um serviço externo. Em cada card, "Quero ver" salva o filme na Minha lista, e o menu "⋯" tem "Já assisti" (com estrelas) e "Não tenho interesse", que tiram o filme da lista na hora: o feedback precisa ter efeito visível, senão o usuário para de clicar.

---

## Slide 11 — Etapa 4: Transparência e Critérios (Explainable AI)

**11.a: O app explica por diretor, horário de consumo e comunidade, como no slide?**
Não. O slide é uma ilustração genérica de explicabilidade (e usa uma interface de terceiros como fundo). O projeto não tem dados de diretor nem de horário de consumo. As explicações que ele dá vêm das duas partes do score:
- **colaborativa:** o filme escolhido mais parecido ("Porque você curtiu Matrix"), com o cosseno;
- **conteúdo:** os gêneros em comum com o perfil;
- **pesos:** as duas parcelas do score e o α.

**11.b: Onde ficam esses critérios?**
Em dois níveis, porque a tela atendia dois públicos. Para quem quer achar um filme, o critério está na própria estrutura da tela ("Porque você curtiu X"). Para quem avalia o case, a página **Bastidores** mostra como o modelo decide, as parcelas do score, o laboratório do α com a curva Precision@10 × α, as métricas offline e o engajamento. Quem quer achar um filme não precisa saber o que é α.

**11.c: Há algum cuidado especial na explicação?**
Sim, três.
- O motivo exibido só cita filmes com nota alta ("Porque você deu 5 estrelas para X"); ninguém quer ler "porque você odiou X".
- As notas baixas aparecem em "Adicionar" ("mostrando menos parecidos com…"), com como desfazer, porque um sinal negativo invisível e sem desfazer prende a pessoa.
- Com α = 0 a explicação não cita o cosseno, que não pesou na conta.

**11.d: Qual é o limite dessa explicabilidade?**
A parte colaborativa só consegue dizer "parecido com X". Ela não sabe dizer *por que* os dois filmes são parecidos, porque as dimensões do embedding não têm nome. O conteúdo explica bem; a colaborativa, não. Essa é a troca que o α controla.

---

## Slide 12 — O Efeito Flywheel do Engajamento Contínuo

**12.a: O ciclo do slide existe no projeto?**
Em parte. Dentro de uma sessão, sim: cada nota em "Já assisti" realimenta o perfil e a lista se refaz na hora. Entre sessões, não: o modelo é treinado uma vez e não é re-treinado com o uso. O re-treino periódico fica como próximo passo, junto com busca aproximada de vizinhos (ANN) para catálogos grandes.

**12.b: Mais engajamento é garantido?**
Não. O flywheel é uma hipótese, e as métricas offline não conseguem confirmá-la: elas medem se o modelo acerta o que o usuário **já viu**, e engajamento é comportamento futuro diante de recomendações que mudam esse comportamento. A aplicação deixa a medição pronta; falta ter usuários reais.

**12.c: Como seria medido?**
Por um teste A/B embutido no app (`RECSYS_AB=1`, em [engagement.py](../src/recsys/engagement.py)):
- **Grupos:** controle = popularidade (o que existe sem o modelo) e tratamento = híbrido com α = 0,7. O controle não revela ao usuário que está no grupo de controle, e durante o experimento ninguém mexe no α, para não contaminar os grupos.
- **Sorteio:** hash SHA-256 de um id anônimo (`?uid=` na URL) com um *salt*. É determinístico (mesmo usuário, mesmo grupo, sem guardar estado) e equilibrado (~50/50, testado com 2.000 ids).
- **Eventos:** cada filme exibido gera uma impressão com a posição na lista, porque sem denominador não há taxa: 10 cliques em 20 exibições é bem diferente de 10 em 2.000. As ações são "Quero ver" (a métrica principal), "Já assisti" e "Não tenho interesse". Tudo em SQLite, sem nenhum dado pessoal.
- **Análise:** taxa de "Quero ver" por impressão em cada grupo, com teste z de duas proporções; métricas de guarda; viés de posição; e um veredito explícito, inclusive "inconclusivo", com o tamanho de amostra que falta. Detectar um aumento de 10% sobre uma taxa-base de 5% exige ~31 mil impressões por grupo.

**12.d: O flywheel tem algum risco?**
Sim. Um ciclo que só reforça o que o usuário já curte também reforça a bolha de filtro (possível com α baixo) e o viés de popularidade (o que é muito recomendado é muito clicado, e passa a ser mais recomendado). Por isso o projeto mede cobertura e novidade junto com a precisão, e por isso o peso de um eventual termo de popularidade no score deve ser decidido no teste A/B, não offline.

**12.e: O que faltaria para produção?**
Rodar pelo menos 1 a 2 semanas, para cobrir dias úteis e fins de semana e descontar o efeito novidade; medir retenção (o usuário volta em 7 ou 30 dias?), que exige login; e taxa de conclusão (assistiu de fato?), que exige integração com o player. Com pouco tráfego, *interleaving* é uma alternativa mais barata para comparar dois modelos.

---

## Fechamento

**Resposta à pergunta do case, em uma frase:** os históricos de avaliação treinam embeddings que capturam o gosto coletivo; as preferências do usuário novo são projetadas nesse espaço por similaridade e combinadas com um perfil de gêneros; o app filtra, ordena e explica; e o engajamento, que nenhuma métrica offline mede, fica pronto para ser medido com um teste A/B.

**Três mensagens para levar:**
1. Errar pouco a nota não é ordenar bem: o NCF ganha no RMSE e perde no topo.
2. "Mais profundo" não é melhor para tudo: os embeddings do MF servem melhor à similaridade.
3. A precisão offline favorece o óbvio: a decisão final entre popularidade e modelo é dos usuários, não da métrica.
