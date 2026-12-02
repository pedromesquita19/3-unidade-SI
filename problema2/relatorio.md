# Problema 2 — Rede MLP para detecção de ataques em redes de computadores

## 1. Preparação dos dados

O NSL-KDD contém conexões rotuladas. Foram utilizados os arquivos completos de treino e teste fornecidos no enunciado. O rótulo normal foi codificado como 0 e os demais como 1. A coluna difficulty_level foi descartada. Os 38 atributos numéricos foram padronizados por Z-score, e os três categóricos (protocol_type, service e flag) por one-hot encoding. O ajuste dos transformadores ocorreu exclusivamente no subconjunto de treino; categorias desconhecidas são ignoradas. A dimensão final de entrada foi 121. A divisão estratificada do arquivo de treino reservou 20% para validação (semente 42). Os subconjuntos mantiveram sua ordem original após a divisão; apenas o DataLoader de treinamento embaralha os exemplos por época. O teste oficial permaneceu separado.

| Conjunto | Total | Normal | Ataque |
| --- | --- | --- | --- |
| Treino | 100778 | 53874 | 46904 |
| Validação | 25195 | 13469 | 11726 |
| Teste | 22544 | 9711 | 12833 |

## 2. Implementação da MLP

A classe MLP herda de nn.Module. Cada camada oculta utiliza Linear e ReLU. A saída é um logit escalar sem ativação. A função BCEWithLogitsLoss incorpora a sigmoide internamente; o otimizador Adam utiliza taxa 0.001. Os dados foram encapsulados em TensorDataset e DataLoader, com lotes de 256. A mesma divisão e semente foram utilizadas para comparar três topologias. Dispositivo utilizado: cpu.

## 3. Treinamento e monitoramento

Cada topologia foi treinada por 50 épocas. As perdas são médias ponderadas pelo número de amostras de cada lote. Os pesos de menor loss de validação foram guardados, sem usar o conjunto de teste para selecionar modelos.

| Modelo | Camadas | Parâmetros | Melhor época | Menor loss val | Loss treino final | Loss val final | Early stopping (simulado) | Tempo (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP 1 | [64] | 7873 | 38 | 0.011814 | 0.008325 | 0.012211 | 46 | 85.281487 |
| MLP 2 | [128, 64] | 23937 | 49 | 0.010641 | 0.005425 | 0.011699 | 26 | 89.663931 |
| MLP 3 | [128, 64, 32] | 25985 | 24 | 0.010700 | 0.004575 | 0.015941 | 32 | 95.693142 |

![Curvas de perda de treino e validação](curvas_loss.png)

O modelo selecionado foi **MLP 2**, com camadas ocultas [128, 64], na época **49**, com loss de validação **0.010641**. Nessa época a loss de treino foi 0.005519. Ao final, as perdas de treino e validação foram 0.005425 e 0.011699, respectivamente.

A perda de treino diminuiu após a melhor época, enquanto a perda de validação aumentou: há indício de sobreajuste. A paciência de 8 épocas teria sido atingida na época 26. A simulação não interrompeu o treino; o checkpoint foi escolhido entre todas as 50 épocas. A seleção do melhor checkpoint evita utilizar automaticamente os pesos da última época. A escolha por loss de validação não garante a maior acurácia no teste.

## 4. Avaliação final

Aplicou-se sigmoide aos logits e limiar de 0,5 (probabilidade >= 0,5 indica ataque). A acurácia global foi **78.10%**. A precisão, o recall e o F1-score da classe positiva (ataque) foram **92.59%**, **66.88%** e **77.66%**, respectivamente.

| Classe | Precisão | Recall | F1-score | Suporte |
| --- | --- | --- | --- | --- |
| Normal (0) | 67.98% | 92.93% | 78.52% | 9711 |
| Ataque (1) | 92.59% | 66.88% | 77.66% | 12833 |
| Macro | 80.29% | 79.90% | 78.09% | 22544 |
| Ponderada | 81.99% | 78.10% | 78.03% | 22544 |

![Matriz de confusão](matriz_confusao.png)

| Classe real / Predita | Normal | Ataque |
| --- | ---: | ---: |
| Normal | 9024 | 687 |
| Ataque | 4250 | 8583 |

A matriz indica 9024 verdadeiros negativos, 8583 verdadeiros positivos, 687 falsos positivos e 4250 falsos negativos. A acurácia é (VP+VN)/total; a precisão de ataque é VP/(VP+FP), o recall é VP/(VP+FN) e F1 é a média harmônica da precisão e do recall.

### Qual erro é mais crítico?

Em um IDS, o falso negativo (ataque classificado como normal) é geralmente mais crítico, pois pode permitir que uma intrusão passe despercebida, comprometendo sistemas e dados. Falsos positivos também têm custo operacional, causando alertas desnecessários e eventual bloqueio de tráfego legítimo. Reduzir o limiar tende a diminuir falsos negativos e aumentar falsos positivos; o limiar deve ser escolhido com base nos custos e em dados de validação, nunca ajustado usando o teste. A comparação abaixo é apenas ilustrativa e foi calculada na validação; o resultado final de teste mantém 0,5 conforme o enunciado.

| Limiar | FP | FN | Recall ataque | Taxa FP |
| --- | --- | --- | --- | --- |
| 0.500000 | 35 | 29 | 99.75% | 0.26% |
| 0.300000 | 52 | 18 | 99.85% | 0.39% |

### Limitações

O NSL-KDD é um benchmark histórico e não representa necessariamente ataques e tráfego atuais. O desempenho em laboratório não garante desempenho em produção. Os resultados podem variar ligeiramente com a versão das bibliotecas ou dispositivo.

## Referências

- Canadian Institute for Cybersecurity. [NSL-KDD dataset](https://www.unb.ca/cic/datasets/nsl.html).
- Tavallaee, M.; Bagheri, E.; Lu, W.; Ghorbani, A. A. A detailed analysis of the KDD CUP 99 data set. IEEE CISDA, 2009. [DOI](https://doi.org/10.1109/CISDA.2009.5356528).
- [Dataset indicado no enunciado (Kaggle)](https://www.kaggle.com/datasets/hassan06/nslkdd).
- [Espelho dos arquivos NSL-KDD](https://github.com/jmnwong/NSL-KDD-Dataset).
- [PyTorch — BCEWithLogitsLoss](https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html).
