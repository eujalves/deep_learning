dois tipos de filtragem:
- por conteúdo: usa atributos do filme (gênero, tags, ano). gostou de X -> recomenda filmes parecidos com X. só olha o histórico do próprio usuário.
- colaborativa: usa o padrão de notas de todo mundo, não sabe nada do filme. outros usuários viram Matrix e Star Wars e gostaram dos dois -> você viu Matrix -> recomenda Star Wars.
- híbrida: junta as duas no mesmo modelo (é o caso do CASE 5).

explicabilidade: conteúdo é a mais fácil de explicar ("porque você curtiu filmes de Sci-Fi"). colaborativa só dá "usuários parecidos gostaram", que é vago, e com embeddings vira uma explicação opaca.

esparsidade: no MovieLens só ~1,7% da matriz usuário×filme está preenchida. dois usuários têm pouquíssimos filmes em comum, e semelhança calculada com poucas notas não é confiável -> embedding soluciona isso, porque conecta usuários por cadeias (Ana -> Matrix -> quem viu os dois -> Blade Runner -> Bruno), sem precisar de filme em comum.

superespecialização (filter bubble): prende o usuário em conteúdos sem diversificação. filtragem por conteúdo cai aqui. a colaborativa ajuda na descoberta.

produto escalar: multiplica posição por posição e soma. mede o quanto dois vetores apontam na mesma direção = afinidade usuário·filme.

fatoração de matrizes: os vetores começam aleatórios. Ana dá 5 pro Matrix, o modelo ajusta o vetor da Ana e o vetor do Matrix para que a afinidade calculada fique mais perto de 5. Isso se repete para as ~100 mil notas ao mesmo tempo.

de onde vem a informação do embedding: das notas que o filme recebeu e de quem as deu (não do "ajuste" em si, o ajuste é só o processo).

após o treino, as dimensões costumam capturar fatores latentes, como o quanto é romântico, mas ninguém dá nome a elas (interpretar é inferência nossa).

Ninguém disse ao modelo que Matrix é sci-fi. Ele "descobriu" isso porque o filme é avaliado do mesmo jeito que Blade Runner pelas mesmas pessoas.

cold start: falta de dados para inferir.
- usuário novo: sem notas, não dá para saber o que ele gosta.
- filme novo: sem notas, o embedding do ID fica vazio/aleatório (e um ID novo nem existe na tabela de embeddings -> precisa de um vetor padrão).

Neural Collaborative Filtering (NCF), de He et al., 2017: em vez do produto escalar fixo, concatena os embeddings (usuário + filme + gêneros) e passa por camadas densas. aprende interações não lineares (gosto de Star Wars, mas só os com a padmé) e aceita atributos extras -> vira híbrido.

Honestidade intelectual: Rendle et al., 2020 mostraram que um produto escalar bem ajustado muitas vezes empata ou supera a camada densa em prever notas. "rede mais profunda" não é automaticamente melhor. O ganho mais claro da rede é poder misturar atributos. Isso vale como argumento no case.

para amenizar o cold start de um filme sem nota, o vetor de gêneros (que existe desde o primeiro dia) dá base para a rede prever.

avaliação: separa parte das notas para teste, e essas notas NÃO são usadas no treino. depois compara nota prevista × nota real.
RMSE: o erro médio na escala das notas.
(ainda falta: como separar, aleatório ou mais recentes, e nota × ranking -> Dia 2)

pipeline do app: o modelo pontua, o app decide.
prever notas -> remover filmes já vistos -> ordenar -> top-N -> explicar

O usuário não tem vetor, mas os 5 filmes que ele escolheu têm. São vetores treinados e ricos. A ideia é usá-los.

Estratégia	Como funciona	Natureza
A. Similaridade item-item	Para cada filme do catálogo, mede a proximidade (cosseno) do embedding dele com os embeddings dos 5 escolhidos e ordena.	Colaborativa: usa o que o modelo aprendeu das notas de todo mundo
B. Fold-in	Cria um vetor de usuário novo, congela o resto do modelo e treina só esse vetor por alguns passos com as 5 escolhas.	Mais fiel ao modelo, porém mais lento
C. Perfil de gêneros	Conta os gêneros dos 5 filmes (ex.: 3× Sci-Fi, 2× Ação) e pontua o catálogo por coincidência de gêneros.	Conteúdo, fácil de explicar
Fallback	Se não houver escolhas, mostra os mais bem avaliados com um mínimo de notas.	Popularidade
Pontuação híbrida, que é uma escolha de engenharia e não uma regra: score = α · sim_embedding + (1 − α) · sim_gênero. Você define α, por exemplo 0,7, e pode justificar o valor no case.