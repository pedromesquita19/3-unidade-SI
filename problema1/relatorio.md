# Problema 1 — Rede Adaline para classificação de retornos de radares ionosféricos

Disciplina: Sistemas Inteligentes — UFERSA

## 1. Preparação dos dados

Fonte: [Ionosphere, UCI](https://archive.ics.uci.edu/dataset/52/ionosphere). Foram analisadas 351 amostras, com 34 atributos originais, 225 retornos good (+1) e 126 bad (-1). Valores ausentes: 0. Atributos constantes no treino removidos: atributo_2. Restaram 33 atributos.

Divisão estratificada (semente 42): 280 amostras de treino (179 good, 101 bad) e 71 de teste (46 good, 25 bad). A remoção de constantes e a padronização Z-score foram ajustadas apenas no treino e reaplicadas ao teste.

### Justificativa algébrica

A saída linear é z = Xw + b. A perda é J = (1/2m) Σ(y − z)². A regra Delta em lote atualiza w ← w + η Xᵀ(y − z)/m e b ← b + η média(y − z). A padronização x' = (x − μ)/σ equilibra a escala dos atributos e evita que magnitudes muito distintas dominem as atualizações. A Hessiana H = X̃ᵀX̃/m, com X̃ contendo a coluna do bias, determina a estabilidade: 0 < η < 2/λmax(H). A normalização pode melhorar o condicionamento, mas não elimina correlações nem garante estabilidade para qualquer η. O limite calculado no treino foi 0.224155.

## 2. Implementação e estudo das taxas

Adaline implementada com NumPy, pesos e bias inicializados em zero, descida do gradiente em lote, 200 épocas para todas as taxas. A saída linear é usada na perda; a função sinal é aplicada somente na classificação (z ≥ 0 → +1).

| Taxa η | Loss final | Aumentos da loss | Estável |
|---:|---:|---:|:---:|
| 0.0001 | 0.47198882 | 0 | Sim |
| 0.001 | 0.32977524 | 0 | Sim |
| 0.01 | 0.20163874 | 0 | Sim |
| 0.05 | 0.18733327 | 0 | Sim |
| 0.1 | 0.18538780 | 0 | Sim |

![Curvas de convergência](convergencia.png)

A taxa escolhida foi **0.1**, por apresentar a menor perda final entre as taxas dentro do limite teórico e com curva não crescente (tolerância numérica de 1e-10). A escolha foi realizada sem consultar as métricas de teste. O modelo foi novamente treinado com essa taxa. A perda mede ajuste ao treino, não garante a melhor generalização possível.

## 3. Avaliação no teste

Acurácia global: **0.9296 (92.96%)**.

| Real / predito | bad (-1) | good (+1) |
|---|---:|---:|
| bad (-1) | 20 | 5 |
| good (+1) | 0 | 46 |

![Matriz de confusão](matriz_confusao.png)

| Classe | Precisão | Recall | F1-score | Suporte |
|---|---:|---:|---:|---:|
| bad (-1) | 1.0000 | 0.8000 | 0.8889 | 25 |
| good (+1) | 0.9020 | 1.0000 | 0.9485 | 46 |
| macro | 0.9510 | 0.9000 | 0.9187 | 71 |

A precisão mede a proporção de predições da classe que estão corretas; o recall mede a proporção de amostras reais da classe identificadas; F1 é a média harmônica das duas. A média macro atribui o mesmo peso às duas classes.

## 4. Erro mais crítico

O erro mais crítico, sob a hipótese de priorizar a segurança operacional, é classificar um retorno bad como good: ocorreu 5 vez(es) no teste. Com good como classe positiva (+1), trata-se de falso positivo. Se bad for considerado o evento de interesse (alarme), é um falso negativo do alarme. Esse erro pode ocultar uma perturbação ou falha de transmissão e impedir a adoção de medidas corretivas. O erro inverso (good como bad, 0 caso(s)) pode provocar alarmes desnecessários. Em aplicações reais, deve-se validar o custo dos erros e considerar ajustar o limiar em dados de validação para ampliar o recall de bad, sem utilizar o teste para esse ajuste.

## Referências

- UCI Machine Learning Repository. [Ionosphere](https://doi.org/10.24432/C5W01B).
- Scikit-learn. [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html).
