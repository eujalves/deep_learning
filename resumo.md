# Resumo do Sistema — Recomendador de Filmes (Case 5)

Este documento explica, em linguagem simples, o que o sistema faz, por que ele foi construído assim e quais decisões guiaram o projeto. Para comandos de instalação, estrutura de pastas e detalhes técnicos, consulte o [README.md](README.md).

---

## 1. Qual é o objetivo do sistema?

O projeto resolve o **Case 5**: usar históricos de avaliações e preferências para recomendar filmes com **Deep Learning**, aumentando o engajamento dos usuários.

Em vez de mostrar a mesma lista de "filmes mais famosos" para todo mundo, a aplicação:
1. Recebe alguns filmes que a pessoa gosta logo na chegada;
2. Gera recomendações personalizadas combinando inteligência de padrões de notas e gêneros dos filmes;
3. Mostra **por que** cada filme foi sugerido (os critérios por trás da escolha);
4. Já deixa pronta a medição de engajamento real (cliques e teste A/B).

---

## 2. Os desafios que o sistema precisa resolver

Criar um bom recomendador não é só "jogar os dados em uma rede neural". Existem três problemas clássicos que moldaram o projeto:

- **Quase ninguém viu os mesmos filmes (esparsidade):** A base usada (MovieLens *ml-latest-small*, com ~100 mil notas de 610 usuários em 9.742 filmes) tem apenas **1,7%** das combinações preenchidas. Se você tentar comparar duas pessoas apenas pelos filmes que ambas viram, raramente vai achar material suficiente.
- **Bolha de filtro vs. caixa-preta:**
  - Recomendar **só por gênero** ("você viu ação, tome mais ação") é fácil de explicar, mas prende a pessoa na mesma bolha.
  - Recomendar **só pelo comportamento de outros usuários** ajuda a descobrir filmes inesperados, mas é difícil de explicar e não funciona para filmes novos que ainda não têm notas.
- **Usuário novo (Cold Start):** Quem acaba de abrir o aplicativo não existe no histórico de treino. O sistema precisa entender o gosto da pessoa na hora, a partir de poucas escolhas.

---

## 3. Como o sistema funciona por dentro

### A ideia central: "Embeddings" (mapas de afinidade)
Durante o treinamento (feito em PyTorch), cada usuário e cada filme vira uma lista de 32 números (um vetor, chamado de *embedding*). Esses números começam aleatórios e vão sendo ajustados aos poucos para que a conta entre usuário e filme chegue perto da nota real que foi dada.

O mais interessante é que **ninguém disse ao modelo que *Matrix* é ficção científica**. Ele aprende isso sozinho porque as mesmas pessoas costumam dar notas parecidas para *Matrix* e *Blade Runner*. Assim, os vetores aproximam filmes parecidos e conectam usuários por cadeias indiretas, resolvendo o problema da falta de filmes em comum.

### Dois modelos treinados (e honestidade nos resultados)
Foram treinados dois modelos para comparar:
- **MF (Fatoração de Matrizes):** modelo mais direto, que mede a afinidade pelo produto escalar entre o vetor do usuário e o do filme.
- **HybridNCF (Rede Neural Híbrida):** junta o vetor do usuário, o vetor do filme e os gêneros em camadas densas de Deep Learning. Por incluir os gêneros, ele consegue dar uma previsão mesmo para filmes novos sem nenhuma nota.

**O que os testes mostraram:**
- O **HybridNCF** foi melhor para **prever o valor exato da nota** (erro RMSE de 0,897 contra 0,924 do MF).
- Porém, na hora de **ordenar uma lista de recomendações**, os vetores do **MF** funcionaram melhor para medir semelhança entre filmes (atingindo Precision@10 de 0,038 contra 0,026 dos vetores do NCF). Isso acontece porque, no MF, a afinidade já é medida diretamente pela proximidade geométrica dos vetores. Por isso, o aplicativo usa os vetores do MF para recomendar.

### A receita híbrida (parâmetro $\alpha$)
Como quem usa o app é um usuário novo (sem vetor próprio no treino), o sistema usa os vetores dos filmes que a pessoa acabou de escolher e calcula uma pontuação combinada:

$$\text{score} = \alpha \cdot (\text{semelhança pelo padrão de notas}) + (1 - \alpha) \cdot (\text{semelhança de gêneros})$$

- As duas partes são colocadas na mesma escala (0 a 1) antes da soma, para que nenhuma domine a outra por acidente.
- O padrão escolhido foi **$\alpha = 0,7$** (70% padrão de notas, 30% gênero): os testes mostraram que essa mistura supera usar só gênero ($\alpha = 0$) ou só padrão de notas ($\alpha = 1$).
- **Fura a bolha sem perder o rumo:** Recomendar só os filmes mais populares acerta bem o que as pessoas já viram no passado, mas cobre apenas **5,9%** do catálogo (os mesmos ~75 sucessos para todo mundo). Com $\alpha = 0,7$, o sistema cobre **84,2%** do catálogo elegível e traz filmes muito menos óbvios.

### Regras práticas de segurança do app
Antes de exibir a lista final, o aplicativo aplica alguns filtros:
- Remove filmes com menos de 20 notas (porque têm poucos dados e vetores pouco confiáveis);
- Remove filmes que a pessoa já escolheu ou avaliou;
- Se a pessoa ainda não escolheu nada, mostra os filmes mais bem avaliados usando **média bayesiana** (evitando que um filme com uma única nota 5 apareça em primeiro lugar).

---

## 4. Como funciona a experiência na tela

A interface (feita em Streamlit) foi separada em duas páginas para não misturar quem quer apenas escolher um filme com quem está avaliando o projeto:

1. **Descobrir (usuário final):**
   - **Chegada visual:** Em vez de forçar a pessoa a lembrar nomes de filmes em uma caixa de texto, a tela inicial mostra uma grade de pôsteres populares para clicar (escolhendo 3 ou mais), além de busca para o restante do catálogo.
   - **Explicação clara:** Em vez de mostrar números técnicos sem contexto, as recomendações aparecem com uma "melhor aposta" em destaque e grupos explicados pelo motivo (ex.: *"Porque você curtiu Matrix"* ou *"Porque você deu 5 estrelas para Matrix"*). As parcelas do cálculo ficam nos Bastidores.
   - **Feedback contínuo:**
     - **Quero ver:** salva na lista pessoal;
     - **Não tenho interesse:** remove o filme da lista;
     - **Já assisti (1 a 5 estrelas):** notas **4 ou 5** entram no gosto da pessoa e refazem as recomendações puxando filmes parecidos; nota **3** é neutra (apenas tira da lista); notas **1 ou 2** empurram filmes parecidos para longe (com opção de desfazer na área de adicionar).
   - **Pôsteres e sinopses:** Se uma chave do TMDB for configurada, o app exibe pôsteres, títulos e sinopses em português (com cache em disco). Sem a chave, tudo continua funcionando com os títulos originais do MovieLens e cartazes tipográficos.

2. **Bastidores (avaliador):**
   - Área dedicada para inspecionar como o modelo pontua os filmes, testar o comportamento do $\alpha$ em tempo real (laboratório com curva de precisão), ver as métricas offline e acompanhar os dados de engajamento.

---

## 5. Como saber se o sistema realmente aumenta o engajamento?

Métricas de laboratório (offline) só respondem se o modelo acerta filmes que o usuário **já assistiu no passado**. Elas não medem se a pessoa vai clicar e se interessar por algo novo no futuro.

Para responder à pergunta central do case, o sistema já registra impressões (quais filmes apareceram e em qual posição) e cliques nos botões em um banco local (`data/events.db`), além de contar com um **Teste A/B** opcional (`RECSYS_AB=1`):
- Cada usuário recebe um identificador anônimo na URL (`?uid=`) e cai sempre no mesmo grupo: **Controle** (vê apenas popularidade, sem modelo) ou **Tratamento** (vê o modelo híbrido com $\alpha = 0,7$, sem poder alterar o controle deslizante para não contaminar o teste).
- Na seção "Funciona com pessoas?" dos Bastidores, o sistema calcula a taxa de "Quero ver" por exibição, aplica teste estatístico (teste *z*) e informa se já há amostra suficiente para concluir qual versão vence.

---

## 6. Principais decisões e limitações assumidas

- **Base de dados (*ml-latest-small*):** Escolhida no lugar do *Netflix Prize* (que é pesado demais, não tem gêneros e envolve restrições de licença/privacidade) e do *ml-100k* (muito antigo, de 1998).
- **Avaliação temporal:** Os 20% de notas mais recentes de cada usuário ficam de fora do treino para o teste. Uma divisão aleatória deixaria o modelo "ver o futuro" e inflaria os resultados.
- **Stack enxuta:** PyTorch na CPU e Streamlit permitiram treinar em ~35 segundos e construir uma interface completa em Python sem precisar de infraestrutura complexa.
- **Limitações conhecidas:**
  - A busca na chegada usa os títulos em inglês da base do MovieLens (traduzir quase 10 mil títulos não compensava para o escopo);
  - Na chegada, o usuário só marca o que gosta (sem dar notas de 1 a 5 logo de cara) para reduzir o atrito no primeiro contato;
  - Em escala real de produção, seria necessário rodar o teste A/B por 1 a 2 semanas, incluir métricas de retenção e usar busca aproximada de vizinhos (ANN) para catálogos gigantes.

---

### Onde ler mais no repositório
- [README.md](README.md): instruções de instalação, comandos para treinar/rodar/testar e arquitetura dos arquivos.
- [case5.md](case5.md): enunciado original do desafio.
- [docs/resposta_case.md](docs/resposta_case.md): resposta estruturada para apresentação do case, com tabelas de métricas.
- [decisoes.md](decisoes.md): registro completo dos desafios enfrentados e do porquê de cada escolha técnica e de interface.
- [notas.md](notas.md): anotações conceituais iniciais sobre filtragem, embeddings e estratégias de recomendação.
