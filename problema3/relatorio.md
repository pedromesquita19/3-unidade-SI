# Problema 3 — CNN para classificação de uso e cobertura do solo

## 1. Preparação dos dados

EuroSAT RGB: 27000 imagens, 10 classes, resolução 64 × 64, três canais. Semente: 42.

| Classe | Total | Treino | Validação | Teste |
|---|---:|---:|---:|---:|
| AnnualCrop | 3000 | 2100 | 450 | 450 |
| Forest | 3000 | 2100 | 450 | 450 |
| HerbaceousVegetation | 3000 | 2100 | 450 | 450 |
| Highway | 2500 | 1750 | 375 | 375 |
| Industrial | 2500 | 1750 | 375 | 375 |
| Pasture | 2000 | 1400 | 300 | 300 |
| PermanentCrop | 2500 | 1750 | 375 | 375 |
| Residential | 3000 | 2100 | 450 | 450 |
| River | 2500 | 1750 | 375 | 375 |
| SeaLake | 3000 | 2100 | 450 | 450 |
| Total | 27000 | 18900 | 4050 | 4050 |

A razão entre a maior e a menor classe é 1.50. As frequências variam de 7.41% a 11.11%; portanto, o conjunto não é perfeitamente balanceado, mas a diferença de tamanho entre classes pode ser quantificada por essa razão. A divisão estratificada preserva as proporções.

![Cinco imagens por classe](exemplos_classes.png)

As imagens são convertidas em tensores [0,1] e normalizadas por canal usando z = (x − média)/desvio-padrão. As estatísticas são calculadas somente sobre o treino, evitando vazamento de dados.

| Canal | Média | Desvio-padrão |
|---|---:|---:|
| R | 0.343901 | 0.202425 |
| G | 0.379954 | 0.136683 |
| B | 0.407549 | 0.115408 |

DataLoaders com batch 64; somente o treino é embaralhado.

## 2. Topologia da CNN

Entrada RGB → Conv(32) → ReLU → MaxPool → Conv(64) → ReLU → MaxPool → Conv(128) → ReLU → MaxPool → Flatten(8192) → Linear(128) → ReLU → Linear(10).

Todas as convoluções usam kernel 3 × 3, stride 1 e padding 1. Max pooling 2 × 2 com stride 2. A saída contém logits; a CrossEntropyLoss incorpora log-softmax. O Adam otimiza os pesos.

Parâmetros treináveis: 1,143,242. Taxa de aprendizagem: 0.001. Épocas por modelo: 30. Dispositivo: cuda.

## 3. Treinamento e monitoramento

Os dois modelos usam os mesmos índices, pesos iniciais, hiperparâmetros e critério de seleção. O treinamento completa as 30 épocas solicitadas e restaura o checkpoint de menor loss de validação. A parada antecipada é monitorada com paciência de 5 épocas, sem interromper a execução; um sinal anterior não impede que uma época posterior seja melhor.

### CNN sem augmentation

![Curvas de loss e acurácia](curvas_sem_augmentation.png)

Melhor época: 7. Menor loss de validação: 0.351626. Acurácia de validação nessa época: 88.42%.

Loss final de treino/validação: 0.023377 / 0.654654. Acurácia final de treino/validação: 99.17% / 89.38%.

Há indício de sobreajuste após a melhor época: a loss de treino caiu enquanto a loss de validação aumentou.

A paciência de 5 épocas foi atingida pela primeira vez na época 12; a parada antecipada poderia ser considerada, mas o melhor checkpoint global foi preservado.

### CNN com augmentation

![Curvas de loss e acurácia](curvas_com_augmentation.png)

Melhor época: 22. Menor loss de validação: 0.223547. Acurácia de validação nessa época: 92.86%.

Loss final de treino/validação: 0.107205 / 0.240245. Acurácia final de treino/validação: 96.23% / 93.23%.

Há indício de sobreajuste após a melhor época: a loss de treino caiu enquanto a loss de validação aumentou.

A paciência de 5 épocas foi atingida pela primeira vez na época 27; a parada antecipada poderia ser considerada, mas o melhor checkpoint global foi preservado.

## 4. Avaliação no teste e análise dos erros

As métricas foram calculadas no teste independente com os pesos selecionados pela validação. Os pares de classes são ordenados pela soma dos erros nas duas direções (CM[i,j] + CM[j,i]). As hipóteses abaixo são interpretações de possíveis semelhanças entre classes; as imagens permitem confrontá-las visualmente.

### CNN sem augmentation

Acurácia global: **89.43%**.

![Matriz de confusão](matriz_sem_augmentation.png)

| Classe | Precisão | Recall | F1-score | Suporte |
|---|---:|---:|---:|---:|
| AnnualCrop | 87.28% | 90.00% | 88.62% | 450 |
| Forest | 98.25% | 87.56% | 92.60% | 450 |
| HerbaceousVegetation | 83.51% | 87.78% | 85.59% | 450 |
| Highway | 88.62% | 78.93% | 83.50% | 375 |
| Industrial | 88.70% | 98.40% | 93.30% | 375 |
| Pasture | 90.33% | 90.33% | 90.33% | 300 |
| PermanentCrop | 82.14% | 79.73% | 80.92% | 375 |
| Residential | 96.70% | 97.78% | 97.24% | 450 |
| River | 86.94% | 83.47% | 85.17% | 375 |
| SeaLake | 91.10% | 97.78% | 94.32% | 450 |
| **Macro** | 89.36% | 89.18% | 89.16% | — |

Três pares mais confundidos:

1. **HerbaceousVegetation × PermanentCrop** — 61 erros (HerbaceousVegetation → PermanentCrop: 20; sentido inverso: 41). Cultivos, pastagens e vegetação herbácea podem compartilhar tons verdes/marrons, texturas vegetais e padrões de talhões; a distinção de espécies ou ciclos de cultivo pode não ser visível em RGB.
   Exemplos (índice no dataset; real → predita): 7451: HerbaceousVegetation → PermanentCrop; 16396: PermanentCrop → HerbaceousVegetation; 7173: HerbaceousVegetation → PermanentCrop.
2. **Highway × River** — 41 erros (Highway → River: 18; sentido inverso: 23). Rios e rodovias podem compartilhar estruturas alongadas e curvas, com margens contrastantes; a CNN pode confundir essas geometrias.
   Exemplos (índice no dataset; real → predita): 11412: Highway → River; 23529: River → Highway; 9782: Highway → River.
3. **Forest × SeaLake** — 34 erros (Forest → SeaLake: 34; sentido inverso: 0). Recortes com margens de água, sombra ou vegetação adjacente podem misturar padrões das duas classes; observe a proporção de água e o contexto nos exemplos.
   Exemplos (índice no dataset; real → predita): 5466: Forest → SeaLake; 4442: Forest → SeaLake; 5242: Forest → SeaLake.

![Exemplos reais de erros](erros_sem_augmentation.png)

**Observação visual dos exemplos:** nos recortes Highway/River, aparecem faixas estreitas e alongadas que atravessam a vegetação; o rio tem traçado sinuoso, enquanto as rodovias apresentam faixas e cruzamentos. Nos exemplos Forest → SeaLake, predominam tons escuros azulados e verdes, com poucos contornos evidentes na escala de 64 × 64, o que pode dificultar a distinção. Os recortes de HerbaceousVegetation/PermanentCrop apresentam texturas vegetais ou limites de parcelas, por vezes pouco definidos. Essas semelhanças são hipóteses explicativas, não evidência causal sobre as características internas aprendidas pela CNN.

### CNN com augmentation

Acurácia global: **92.86%**.

![Matriz de confusão](matriz_com_augmentation.png)

| Classe | Precisão | Recall | F1-score | Suporte |
|---|---:|---:|---:|---:|
| AnnualCrop | 90.47% | 90.67% | 90.57% | 450 |
| Forest | 94.84% | 98.00% | 96.39% | 450 |
| HerbaceousVegetation | 92.49% | 87.56% | 89.95% | 450 |
| Highway | 95.53% | 91.20% | 93.32% | 375 |
| Industrial | 94.60% | 98.13% | 96.34% | 375 |
| Pasture | 85.93% | 93.67% | 89.63% | 300 |
| PermanentCrop | 88.17% | 87.47% | 87.82% | 375 |
| Residential | 92.66% | 98.22% | 95.36% | 450 |
| River | 93.06% | 89.33% | 91.16% | 375 |
| SeaLake | 99.29% | 93.78% | 96.46% | 450 |
| **Macro** | 92.70% | 92.80% | 92.70% | — |

Três pares mais confundidos:

1. **HerbaceousVegetation × PermanentCrop** — 36 erros (HerbaceousVegetation → PermanentCrop: 12; sentido inverso: 24). Cultivos, pastagens e vegetação herbácea podem compartilhar tons verdes/marrons, texturas vegetais e padrões de talhões; a distinção de espécies ou ciclos de cultivo pode não ser visível em RGB.
   Exemplos (índice no dataset; real → predita): 7173: HerbaceousVegetation → PermanentCrop; 16474: PermanentCrop → HerbaceousVegetation; 7657: HerbaceousVegetation → PermanentCrop.
2. **AnnualCrop × PermanentCrop** — 29 erros (AnnualCrop → PermanentCrop: 22; sentido inverso: 7). Cultivos, pastagens e vegetação herbácea podem compartilhar tons verdes/marrons, texturas vegetais e padrões de talhões; a distinção de espécies ou ciclos de cultivo pode não ser visível em RGB.
   Exemplos (índice no dataset; real → predita): 1581: AnnualCrop → PermanentCrop; 17308: PermanentCrop → AnnualCrop; 1534: AnnualCrop → PermanentCrop.
3. **HerbaceousVegetation × Residential** — 21 erros (HerbaceousVegetation → Residential: 21; sentido inverso: 0). Áreas de transição urbano-rural podem conter vias, construções e vegetação no mesmo recorte; padrões de bordas ou cores podem ser compartilhados.
   Exemplos (índice no dataset; real → predita): 7510: HerbaceousVegetation → Residential; 7995: HerbaceousVegetation → Residential; 6459: HerbaceousVegetation → Residential.

![Exemplos reais de erros](erros_com_augmentation.png)

**Observação visual dos exemplos:** os recortes AnnualCrop/PermanentCrop exibem parcelas agrícolas com faixas e limites geométricos semelhantes, enquanto os exemplos HerbaceousVegetation → Residential apresentam superfícies heterogêneas, com caminhos e manchas de tons claros e escuros que podem lembrar padrões de ocupação urbana. A classe HerbaceousVegetation permanece difícil em áreas com padrões mistos. A interpretação visual não comprova a causa interna de cada erro.

## 5. Comparação com e sem data augmentation

No segundo treinamento, são aplicados espelhamentos horizontal e vertical com probabilidade 0,5 e rotações aleatórias de até 20 graus (interpolação bilinear). A orientação de uma imagem de satélite não costuma alterar a classe de uso do solo; essas transformações incentivam robustez à orientação. Rotações podem introduzir bordas artificiais. Validação e teste são mantidos sem augmentation para medir desempenho em dados originais de maneira consistente.

As diferenças abaixo são calculadas também com os checkpoints escolhidos e o treino sem augmentation, em modo avaliação, evitando confundir a dificuldade dos batches aumentados com generalização.

| Indicador | Sem augmentation | Com augmentation |
|---|---:|---:|
| Melhor época | 7 | 22 |
| Loss mínima de validação | 0.351626 | 0.223547 |
| Gap absoluto de loss no checkpoint | 0.236315 | 0.104179 |
| Gap absoluto de acurácia no checkpoint | 7.97% | 2.90% |
| Gap absoluto de loss na última época | 0.631277 | 0.133040 |
| Gap absoluto de acurácia na última época | 9.79% | 3.00% |
| Acurácia de teste | 89.43% | 92.86% |
| F1 macro de teste | 89.16% | 92.70% |

Comparação dos pares mais confundidos (união dos três pares de cada modelo):

| Par | Sem augmentation | Com augmentation | Diferença (com − sem) |
|---|---:|---:|---:|
| HerbaceousVegetation × PermanentCrop | 61 | 36 | -25 |
| Highway × River | 41 | 15 | -26 |
| Forest × SeaLake | 34 | 7 | -27 |
| AnnualCrop × PermanentCrop | 31 | 29 | -2 |
| HerbaceousVegetation × Residential | 8 | 21 | +13 |

A augmentation alterou a acurácia em +3.43 pontos percentuais e o F1 macro em +3.54 pontos percentuais. O gap absoluto de acurácia no checkpoint mudou em -5.07 pontos percentuais e o gap de loss em -0.132136. Um gap menor pode indicar menor sobreajuste, mas deve ser interpretado junto às métricas de teste; um único split e uma única semente não estabelecem superioridade universal.

## Referências

- EuroSAT: https://github.com/phelber/EuroSAT
- Helber et al. EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification. https://arxiv.org/abs/1709.00029
- PyTorch EuroSAT: https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.EuroSAT.html
