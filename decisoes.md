desafios e decisões do projeto (case 5). formato: desafio -> decisão -> por quê.

stack
- interface: precisava ser simples e em python -> streamlit. por quê: seletor de filmes, slider de α e cards saem em poucas linhas, sem front separado. fastapi + html seria mais "produção", mas é código que não agrega ao case.
- framework de DL: estou no python 3.14 e o tensorflow não tem wheel para 3.14 -> pytorch cpu. por quê: roda no ambiente atual, e o NCF fica explícito (embedding, concat, camadas densas) e didático. plano B: venv com python 3.12.
- sem gpu -> ml-latest-small (~100k notas). treina em minutos na cpu.

dados
- qual movielens: o ml-100k é de 1998 (filme que ninguém reconhece), o ml-1m é pesado -> ml-latest-small. por quê: títulos recentes (o usuário consegue escolher o que conhece), tem gêneros e tem a mesma esparsidade das notas (~1,7%).
- netflix prize: grande demais, não tem gênero e tem questão de licença/privacidade -> fica de fora, citado só como referência.
- IDs do movielens não são contíguos e nn.Embedding precisa de índice 0..N-1 -> mapeamento userId/movieId para índice, salvo junto com o modelo.
- "(no genres listed)" -> vetor de gêneros zerado. o filme ainda existe, só não tem contribuição de conteúdo.
- ano vem dentro do título "Matrix, The (1999)" -> extrair com regex. serve para exibir e para um filtro opcional.

modelo
- dot product vs rede: rendle 2020 mostra que um MF bem ajustado empata com o NCF -> treinar os dois (MFBaseline e HybridNCF) e comparar o RMSE. por quê: honestidade intelectual. se o NCF não ganhar, o argumento a favor dele é misturar atributos (gêneros), não ser "mais profundo".
- híbrido no próprio modelo: concat(emb_user, emb_item, gêneros projetados) -> MLP. por quê: os gêneros existem desde o dia 1, então um filme novo sem nota ainda recebe previsão razoável (cold start de item).
- tamanho dos embeddings: 32. dataset pequeno, dimensão grande decora (overfitting). dropout + early stopping pela validação.
- seed fixa -> resultado reprodutível na apresentação.

avaliação
- aleatório ou temporal (pendência do dia 2): -> temporal por usuário (as últimas 20% notas de cada um vão para o teste). por quê: o split aleatório deixa o modelo "ver o futuro" e infla a métrica. a aleatória fica atrás de uma flag, para comparar.
- nota × ranking: RMSE mede o erro da nota, mas o app entrega uma lista -> reportar RMSE/MAE e também Precision@10/Recall@10 (relevante = nota >= 4). por quê: um modelo pode errar pouco a nota e ainda ordenar mal o topo.

cold start do usuário (o usuário do app não existe no treino)
- ele não tem vetor, mas os filmes que escolheu têm -> usar os embeddings deles (estratégia A) + perfil de gêneros (C).
- fold-in (B) descartado: mais fiel ao modelo, mas treina na hora de cada clique, é mais lento e tem mais código. fica como melhoria futura.
- score = α·sim_embedding + (1−α)·sim_gênero, α = 0,7. por quê: a parte colaborativa traz a descoberta (fura a filter bubble) e a de gênero ancora e explica. 0,7 é escolha de engenharia, não regra. o slider na UI deixa ver o efeito: α=0 é só conteúdo, α=1 é só colaborativa.
- escalas diferentes: o cosseno do embedding fica em [-1, 1] e costuma ser baixo; o de gênero fica em [0, 1]. somar direto faria o gênero dominar, qualquer que fosse o α -> normalizar cada parte (min-max sobre os candidatos) antes de misturar. por quê: assim o α significa de fato "peso relativo".
- app com modelo treinado em tudo: a avaliação usa o split, mas o modelo do app é re-treinado com 100% das notas, pelo nº de épocas que o early stopping achou. por quê: o teste serve para medir; para recomendar, quanto mais nota, melhor o embedding.
- sem escolha nenhuma -> fallback por popularidade com média bayesiana. por quê: a média simples põe no topo um filme com uma única nota 5.

o app decide (pipeline: pontuar -> remover vistos -> ordenar -> top-N -> explicar)
- filme com poucas notas tem embedding ruim (quase aleatório) e aparece com cosseno alto por acaso -> filtro de mínimo de notas (padrão ~20, ajustável).
- remover os filmes escolhidos, senão o topo é o próprio Matrix.
- explicabilidade: a parte colaborativa sozinha só diz "usuários parecidos gostaram" (vago) -> mostrar o filme escolhido mais próximo ("porque você escolheu Matrix", com o cosseno), os gêneros em comum, as duas parcelas do score e o α. por quê: o case pede explicitamente "apresente os critérios". (depois, no redesenho: o motivo virou grupos "porque você curtiu X", e as parcelas e o α foram para os bastidores. ver "interface".)
- não interpretar as dimensões do embedding como "romance", "ação" etc. ninguém deu nome a elas, seria inferência minha.

o que os dados mostraram (depois de treinar)
- nota × ranking na prática: o NCF ganha no RMSE (0,897 contra 0,924 do MF; a média global faz 1,069), mas usado para ordenar o catálogo inteiro o P@10 dele cai para ~0,001. ele põe no topo filmes obscuros com poucas notas altas. com o filtro de mínimo de notas sobe para 0,019, e o MF fica em 0,049 -> a avaliação de ranking usa o mesmo filtro do app. por quê: errar pouco a nota não garante ordenar bem o topo (cremonesi et al., 2010). é argumento para o case.
- avaliar o que o app faz de verdade: o P@10 por nota prevista não é a estratégia do app. -> simular usuário novo: para cada usuário de teste, as 5 notas >= 4 mais recentes do treino viram as "escolhas", e o top-10 do recomendador é comparado com o que ele avaliou bem no teste. o recommender da avaliação usa embeddings e estatísticas só do treino, para não vazar.
- de qual modelo vêm os embeddings da similaridade: com NCF o melhor P@10 foi 0,026; com MF, 0,038 -> o app usa os embeddings do MF (configurável com --emb-source). por quê: no MF a afinidade é o próprio produto escalar, então o cosseno entre vetores tem significado geométrico. no NCF os vetores passam por camadas densas, e nada obriga que filmes parecidos fiquem próximos. o NCF segue como o melhor previsor de nota. é o argumento de rendle aplicado: "mais profundo" não é automaticamente melhor para tudo.
- α deixou de ser chute: com embeddings MF, P@10 ficou 0,022 (α=0) -> 0,030 (0,3) -> 0,034 (0,5) -> 0,038 (0,7) -> 0,038 (0,85) -> 0,032 (1,0). é um U invertido: o híbrido supera cada parte sozinha, e 0,7 fica no topo.
- popularidade ainda vence offline (P@10 0,050). por quê: o movielens é concentrado em sucessos e a métrica offline não premia descoberta (o usuário só pode "acertar" filmes que ele de fato viu). não é motivo para recomendar só popular, o app vira o mesmo para todo mundo. melhoria futura: um termo de popularidade no score, ou medir cobertura/novidade junto com a precisão.
- então medir o que a precisão não premia: cobertura (fração do catálogo elegível que aparece em algum top-10) e novidade (-log2 da fração de usuários que avaliaram o filme). resultado: popularidade tem cobertura 5,9% e novidade 2,05 (os mesmos ~75 filmes para todo mundo, vistos por ~1/4 dos usuários). o híbrido com α=0,7 tem cobertura 84% e novidade 3,69 (filmes vistos por ~1/13). por quê: a precisão offline favorece o óbvio, e a cobertura/novidade mostram o custo disso. a decisão de verdade entre os dois só sai com usuários (teste A/B, abaixo).
- empates com α=0: vários filmes têm exatamente o mesmo perfil de gênero (Action|Sci-Fi|Thriller), e a ordem saía pela ordem do catálogo (Godzilla 1998 no topo) -> desempate pela média bayesiana. com α=0 a explicação também não cita o cosseno, que não pesou na conta.
- pandas 3 (copy-on-write) devolve array somente leitura em to_numpy() -> .copy() onde o array é modificado.

engajamento (o objetivo do case, que nenhuma métrica offline mede)
- offline só mede se o modelo acerta o que o usuário já viu. engajamento é comportamento futuro -> deixar a medição pronta, dependendo só de ter usuários.
- botões em cada card: 👍 quero ver (interesse, a métrica principal), 👁 já vi (recomendação óbvia, sinal de baixa novidade), 👎 não me interessa (rejeição). "já vi" e "não me interessa" tiram o filme da lista na hora. por quê: o feedback tem efeito visível, senão o usuário para de clicar. (depois: os emojis viraram "quero ver" + menu "⋯" com "já assisti" em estrelas de 1 a 5 e "não tenho interesse". ver "interface" e "notas em estrelas".)
- impressões também são gravadas (filme + posição na lista). por quê: sem denominador não há taxa. 10 cliques em 20 exibições é bem diferente de 10 em 2.000. a impressão só é registrada quando a lista muda, porque o streamlit re-executa o script a cada interação e contaria a mesma lista várias vezes.
- armazenamento: sqlite local (data/events.db), com o caminho trocável por RECSYS_EVENTS_DB. por quê: vem com o python, aguenta escrita concorrente de algumas sessões e exporta para csv. em produção, seria um pipeline de eventos.
- quem é o usuário: o app não tem login -> id anônimo no parâmetro ?uid= da URL. o mesmo link mantém o mesmo usuário e o mesmo grupo. não grava nenhum dado pessoal.
- teste A/B opcional (RECSYS_AB=1). por quê opcional: no modo demo o slider de α precisa existir; no experimento ele some, senão o usuário mexe e contamina os grupos. (depois: o usuário final deixou de ver o α em qualquer modo; o slider mora só no laboratório dos bastidores.)
- controle = popularidade, tratamento = híbrido α=0,7. por quê: a pergunta do case é "o modelo aumenta o engajamento?", então o controle tem que ser o que existe sem modelo. o controle não revela ao usuário que está no grupo de controle.
- sorteio por hash do id (sha256 + salt), sem guardar estado. por quê: determinístico (mesmo usuário, mesmo grupo) e equilibrado (~50/50, testado com 2.000 ids). trocar o salt = novo experimento.
- análise (hoje na seção "funciona com pessoas?" dos bastidores, com veredito explícito e aviso de amostra insuficiente): taxa de "quero ver" por impressão em cada grupo, teste z de duas proporções (implementado com math, sem scipy), tamanho de amostra necessário quando o resultado é inconclusivo, taxa por posição (viés de posição) e exportação em csv.
- o que fica para produção: rodar 1-2 semanas (efeito novidade, sazonalidade semanal), métrica de retenção (o usuário volta?), que pede login, e a taxa de conclusão (assistiu de fato), que pede integração com o player.

interface (redesenho com a skill deslop; os rascunhos da skill não ficaram no repositório, e a régua visual vive em .streamlit/config.toml e app/ui.py, resumida no readme)
- a tela misturava dois públicos: quem quer achar um filme e quem avalia o case (α, score, contagem de candidatos, abas de métricas) -> duas páginas: Descobrir (usuário final) e Bastidores (avaliador, com o α como laboratório). por quê: o usuário final não precisa saber o que é α. o avaliador ganha uma área inteira para o modelo.
- escolher filmes por um dropdown de nomes exige lembrar -> a chegada virou uma grade de pôsteres populares para clicar (mínimo de 3), com busca para o resto. por quê: reconhecer é mais fácil que lembrar (nielsen #6), e a antiga tela de popularidade virou o próprio seletor.
- o porquê ficava escondido num expander "critérios" em cada card, enquanto o score sem escala aparecia -> as recomendações são agrupadas pelo filme escolhido mais parecido ("porque você curtiu X"), e a melhor aposta ganha destaque. por quê: o motivo vira estrutura, nenhum card precisa repetir texto, e o case pede "apresente os critérios".
- títulos em inglês -> título, sinopse, pôster e backdrop em pt-BR do tmdb, com cache em disco. a busca continua em inglês (traduzir 9,7 mil títulos não compensa); fica como limitação aceita.
- identidade "sala escura": fundo quase-preto azulado e um único acento âmbar, só para ação e nota. o pôster é a cor. fonte instrument sans. efeitos temáticos na chegada: película no contador e pôster aceso. acabamento: o backdrop do filme atrás do destaque, com o texto protegido por degradê.
- o olhar de fora (3 agentes sem contexto, um por caminho) achou o que eu não vi:
  - o rótulo do α ("mais descoberta") contradizia a novidade medida, que cai com α maior -> virou "gênero ← → padrão de notas";
  - 0,056 e 0,050 pareciam inconsistentes -> os dois protocolos foram nomeados;
  - a amostra minúscula aparecia como evidência -> veredito honesto e aviso de amostra insuficiente;
  - curtir e salvar eram silenciosos -> aviso curto.
- streamlit continua: tema no config.toml, CSS a partir das keys dos widgets (st-key-*), cards em html. o st.html remove <svg> -> os ícones viram máscara css. o select_slider sem value abre em modo valor único -> value explícito (bug pego pelo teste do fluxo).
- bug que só apareceu com o usuário:
  - os pôsteres da chegada não respondiam ao clique, porque a área clicável estava abaixo da imagem;
  - o link "Bastidores" também não respondia, porque o cabeçalho escondido do streamlit continuava por cima da navegação.
  os testes com AppTest e os prints acionavam os botões direto (element.click()), sem passar pelo "o que está sob o cursor" -> teste ponta a ponta com cliques reais de mouse nas coordenadas (tests/test_e2e.py, RECSYS_E2E=1). por quê: AppTest testa a lógica, não a geometria da tela.

limitações assumidas
- filter bubble continua possível com α baixo.
- na chegada (cold start) o perfil é só "gostei", sem nota: são poucas escolhas e a nota criaria atrito no primeiro contato.

notas em estrelas no "já assisti" (depois da chegada)
- "gostei / não gostei" jogava fora a intensidade, e o "não gostei" só escondia o filme, sem virar sinal -> 1 a 5 estrelas (escala do movielens, sem meia estrela) no menu "⋯". peso = nota − 3.
  - quem foi escolhido na chegada vale 1 (um 4 implícito).
  - 4 ou 5: entra no "seu gosto" e puxa os parecidos.
  - 3: neutra, só sai da lista.
  - 1 ou 2: não entra no gosto e empurra os parecidos para longe.
- como entra na conta:
  - sim_emb vira média ponderada (Σ w·cos / Σ|w|);
  - o perfil de gêneros vira soma ponderada, então gênero de filme mal avaliado pesa contra;
  - sem pesos, o resultado é idêntico ao anterior, então a avaliação offline não muda.
- o motivo exibido só cita filmes com peso positivo ("porque você deu 5 estrelas para X"). ninguém quer ler "porque você odiou X".
- sem nenhum peso positivo (só notas baixas): não há do que partir -> popularidade, sem os filmes avaliados.
- as notas baixas aparecem no "adicionar" ("mostrando menos parecidos com…"), com como desfazer. por quê: um sinal negativo invisível e sem desfazer prende a pessoa.
- o evento ja_vi passa a guardar a nota (context.nota). próximo passo: avaliar offline com as notas reais do histórico (pesos na simulação de usuário novo), para medir se o sinal negativo melhora a precisão.

pôsteres
- o movielens não tem imagem -> tmdb. o links.csv do ml-latest-small já traz o tmdbId de cada filme, então não precisa buscar por título (o que daria erro com remakes e homônimos).
- a chave vem da variável de ambiente TMDB_API_KEY, nunca vai para o código ou para o git. sem chave, o app funciona igual, só sem pôster. por quê: a recomendação não pode depender de um serviço externo.
- as chamadas ficam em cache (st.cache_data) -> não repete a requisição a cada interação na UI.
