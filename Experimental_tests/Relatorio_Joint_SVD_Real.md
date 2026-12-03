# Relatório: SVD conjunta dos caminhos secundário e de *feedback* com dados reais

*Documento de trabalho, ainda fora da dissertação. Script: `Joint_SVD_Real.py`; descrição do código: `Joint_SVD_Real.md`; figuras em `figs/`.*

## 1. Objetivo

Verificar se a SVD conjunta, já testada em simulação
(`SVD_Compression/ActiveControl_Python/Joint_SVD_Paths.py`), também funciona com
os caminhos identificados num ensaio real da viga.

Na SVD conjunta, os dois caminhos compartilham as bases U e V, e cada caminho
guarda só um núcleo pequeno (r × r):

X_s ≈ U M_s Vᵀ e X_f ≈ U M_f Vᵀ.

A ideia de comprimir várias respostas ao impulso com bases comuns vem de
Jalmby et al.
[Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf, PDF p. 4, Eq. (9)].

## 2. Ensaio e identificação

- **Ensaio:** `testO1_1_3010_1318.feather`, com fs ≈ 416 Hz e 122 s de dados.
- **Excitação:** ruído no atuador DAC1.
- **Caminho secundário (S):** DAC1 → acelerômetro IMU2, posição superior.
- **Caminho de *feedback* (F):** DAC1 → acelerômetro IMU1, posição inferior.
- **Identificação:** FIR-NLMS (`ActVibModules`) com 8000 coeficientes (19,2 s),
  em uma única passada sobre os dados.

O passo μ foi escolhido por varredura, pelo NMSE da saída prevista:

| μ | 0,3 | **0,4** | 0,5 | 0,6 |
|---|---|---|---|---|
| NMSE S / F (dB) | −9,09 / −9,34 | **−9,32 / −9,65** | −9,18 / −9,52 | −8,91 / −9,24 |

- **μ pequeno:** o filtro não converge numa passada.
- **μ grande:** o desajuste cresce, pois o excesso de MSE é proporcional a μ
  [Artigos/Signal_Processing/Adaptive_Filtering.pdf, p. 92, Eq. (3.49)].
- **Escolha:** μ = 0,4, que fica no meio-termo.

## 3. Metodologia aplicada (`methodology.py`)

**Modos e posto.** Foram encontradas 3 ressonâncias, em 4,94, 31,93 e 88,7 Hz, as
mesmas nos dois caminhos. Pela regra da metodologia, o posto é r = 2 × 3 = **6**,
porque cada modo é um par de polos complexos conjugados.

**Comprimento (5 % de acomodação).** O modo de 5 Hz define o comprimento. Sua
banda de −3 dB tem cerca de um *bin* da FFT de largura, então o amortecimento pelo
método de meia potência depende do próprio tamanho do FIR:

| Tamanho do FIR | ζ em 5 Hz (meia potência) | Comprimento de 5 % |
|---|---|---|
| 2500 | 0,0133 | 4857 |
| 6000 | 0,0052 | 7684 |
| 8000 | 0,0029 | 14044 |

(valores refeitos em 2026-12-02 com μ = 0,4; com 8000 coeficientes, o *bin* da
FFT é de 0,052 Hz, maior que a banda de meia potência do modo de 5 Hz, ~0,028 Hz.)

Pela envoltória da resposta ao impulso, ζ ≈ 0,0024 em 5 Hz, o que exigiria cerca
de 40 s (~16700 coeficientes). Por isso, o número de coeficientes foi definido
pelo patamar de 5 % do **segundo modo (31,93 Hz): 17,42 s → N = 7246**, que cabe
nos 8000 coeficientes identificados. O modo de 5 Hz é truncado antes de chegar
a 5 %.

## 4. Head e tail

**Comprimento da *head*.** As primeiras amostras da resposta não seguem a soma de
exponenciais dos modos. Elas incluem o atraso de transporte (h[0] ≈ 0 em S; h[0]
e h[1] pequenos em F) e componentes rápidas. Essas amostras ficam num FIR direto,
a *head*, e a SVD é aplicada só à *tail*.

Na simulação, d = 2 era exato. Nos dados reais:

- testando d = 0 a 20, o erro com r = 6 cai até d ≈ 5–6 e depois fica estável;
- foi adotado **n_delay = 6 amostras** (14,4 ms), igual para os dois caminhos,
  já que U e V são compartilhados;
- o ganho em relação a d = 2 é pequeno: 0,6 dB em S e 0,4 dB em F (SVD conjunta).

Figura: `figs/Real_head_length.pdf`.

**Dois valores singulares por modo.** Uma soma de m senoides amortecidas,
reorganizada em matriz, "will have rank 2m_s"
[Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf, p. 851, Sec. II].

Na matriz empilhada R × C, os dois valores singulares de um modo não saem iguais.
Na matriz de Hankel da *tail* (1000 × 6243), cada modo aparece como um par quase
igual. A FFT da componente reconstruída de cada par (média nas antidiagonais,
[Artigos/Signal_Processing/SSA_for_time_series.pdf, p. 12–13, Sec. 2.1.1, Eq. (2.4)])
mostra qual ressonância o par carrega:

| Par | S (σ/σ1) | F (σ/σ1) | Frequência |
|---|---|---|---|
| σ1, σ2 | 1,000; 0,998 | 1,000; 0,998 | 31,9 Hz |
| σ3, σ4 | 0,489; 0,487 | 0,454; 0,453 | 88,6 Hz |
| σ5, σ6 | 0,362; 0,359 | 0,103; 0,102 | 4,95 Hz |
| σ7, σ8 (fora do modelo) | 0,094; 0,094 | 0,077; 0,077 | 93,9 Hz (S) / 92,2 Hz (F) |

- **Os 3 modos do modelo** aparecem como pares nítidos nos dois caminhos.
- **O modo de 5 Hz é fraco no *feedback*:** em F, seu par (0,103) fica pouco
  acima do 4º par (0,077).
- **4ª ressonância:** há uma ressonância fraca perto de 92–94 Hz, mas em
  frequências diferentes em S e F (diferença de 1,7 Hz). Nos outros três modos, a
  diferença é de até 0,01 Hz. Isso indica que não é o mesmo polo nos dois caminhos
  (a verificar).

Figura: `figs/Real_Hankel_pairs.pdf`.

## 5. Resultados: SVD individual × SVD conjunta (r = 6)

N = 7246 (5 % do segundo modo). A matriz da *tail* tem 102 × 71 amostras. Com a
*head* de 6 amostras, o filtro completo tem 7248 coeficientes.

**Precisão:**

| | Erro relativo dos coef. S / F | NMSE da saída S / F |
|---|---|---|
| FIR completo (7248) | 0 / 0 | −9,24 / −9,56 dB |
| SVD individual | 0,119 / 0,119 | −9,13 / −9,38 dB |
| SVD conjunta | 0,122 / 0,124 | −9,12 / −9,39 dB |

**Recursos (os dois caminhos juntos, métrica da metodologia):**

| | Memória | Coeficientes | Operações | Compressão mem. / coef. / op. |
|---|---|---|---|---|
| FIR | 28992 | 14496 | 28990 | — |
| SVD individual | 17950 | 2088 | 4186 | 38,1 / 85,6 / 85,6 % |
| SVD conjunta | 16984 | **1122** | 4318 | 41,4 / **92,3** / 85,1 % |

Principais pontos:

1. **A SVD conjunta funciona com os dados reais.** O NMSE da saída é praticamente
   igual ao da SVD individual (diferença ≤ 0,01 dB) e fica cerca de 0,1–0,2 dB
   pior que o do FIR completo.
2. **A conjunta usa quase metade dos coeficientes da individual** (1122 contra
   2088). Em relação aos dois FIRs, isso é uma compressão de 92,3 %. As operações
   aumentam pouco (+3 %), por causa dos núcleos 6 × 6.
3. **O erro dos coeficientes do *feedback* é maior na conjunta** (0,124 contra
   0,119). Isso não aparece no NMSE da saída, mas mostra que as bases comuns
   favorecem o caminho secundário em F.
4. **Ângulos principais entre os subespaços de posto 6 de S e F:**
   - U: 43,5°, 26,1°, 3,5°, 3,2°, 2,1°, 1,7°;
   - V: 36,2°, 21,1°, 3,3°, 2,5°, 0,8°, 0,8°.

   Um ângulo de 0° indica uma direção presente nos dois subespaços, e um de 90°,
   uma direção ortogonal a todo o outro subespaço; cos²θ é a fração da energia
   dessa direção que está no outro subespaço. Quatro direções são comuns
   (≤ 3,5°, cos²θ ≈ 1), vindas dos dois modos fortes (32 e 89 Hz). As duas
   últimas são comuns só em parte (cos²θ = 0,53 e 0,81 em U; 0,65 e 0,87 em V).
   Minha interpretação, não verificada: na matriz empilhada de F,
   σ5…σ8 = 0,087; 0,079; 0,076; 0,071 são quase iguais, então a 5ª e a 6ª
   direções de F não são bem definidas, e o modo de 5 Hz, fraco em F, se mistura
   com a componente de 92–94 Hz e com o ruído (valores singulares próximos causam
   mistura, Golyandina2013, p. 48). Por isso esses ângulos são instáveis: com o
   FIR de 8000 coeficientes eles eram 87° e 82°.
5. **Com o mesmo número de coeficientes, a conjunta tem menor erro.** Na curva de
   erro × coeficientes (`figs/Real_Joint_nonshared.pdf`), a conjunta fica abaixo
   da individual nos dois caminhos.

Figuras: `figs/Real_Joint_S_values.pdf`, `figs/Real_Joint_freq_error.pdf` e
`figs/Real_Joint_nonshared.pdf`.

## 6. Piso de ruído da identificação

**Método.** A identificação é repetida com 250 coeficientes **não causais**, com
a entrada adiantada em 250 amostras. Usa o mesmo NLMS: uma passada, μ = 0,4 e a
mesma média de 5 s.

- Os caminhos são causais e o ensaio é em malha aberta, então o valor verdadeiro
  desses coeficientes é zero. O que eles contêm é só o ruído de estimação.
- A entrada é praticamente branca, então esse ruído tem quase a mesma variância
  em todos os coeficientes. Para o LMS com entrada branca, a covariância do erro
  dos coeficientes é proporcional à identidade
  [Artigos/Signal_Processing/Adaptive_Filtering.pdf, p. 603, Eq. (15.52)].
- Com isso, a energia de ruído do FIR de 7248 coeficientes é estimada como
  7248 × média(coef. não causais²).
- Com 250 coeficientes, o próprio piso tem incerteza de cerca de ±0,4 dB.

**Energia total (relativa a ‖h‖²):**

| | SVD individual | SVD conjunta | Piso de ruído |
|---|---|---|---|
| Secundário | −18,5 dB | −18,2 dB | **−14,3 dB** |
| *Feedback* | −18,5 dB | −18,1 dB | **−15,9 dB** |

- Nos dois caminhos, o erro das duas compressões fica **abaixo do piso de ruído**.
  A folga da SVD conjunta é de 3,9 dB em S e 2,2 dB em F.
- O piso é bem mais alto do que na versão anterior do script, que tinha cerca de
  −19 a −21 dB com 5267 coeficientes, μ = 0,1 e várias passadas. O motivo é a
  configuração atual: uma passada com μ = 0,4 gera mais desajuste
  [Artigos/Signal_Processing/Adaptive_Filtering.pdf, p. 92, Eq. (3.49)].

**Por faixa de frequência** (`figs/Real_Joint_freq_error.pdf`, médias em 5 Hz):

| Freq. | Piso S | Ind. S | Conj. S | Piso F | Ind. F | Conj. F |
|---|---|---|---|---|---|---|
| 5 Hz | −9,1 | −24,1 | −22,2 | −15,0 | **−7,0** | −17,5 |
| 32 Hz | +1,7 | −20,6 | −20,1 | +3,8 | −17,4 | −18,0 |
| 89 Hz | −5,1 | −14,0 | −15,4 | −2,7 | −12,2 | −12,4 |
| 93 Hz | +1,0 | −1,7 | −1,5 | −4,4 | **−1,7** | **−0,5** |
| 60 Hz | −14,2 | −16,3 | −15,9 | −18,4 | −19,2 | −18,7 |
| 120 Hz | −13,6 | −13,1 | −13,0 | −16,7 | −16,6 | −16,1 |
| 176 Hz | −23,5 | −22,4 | **−18,6** | −17,1 | **−11,3** | **−10,5** |

(valores em dB)

- **O piso não é plano: ele sobe nas ressonâncias.**
  - Minha interpretação, não verificada: o "ruído" da saída inclui a resposta da
    viga a perturbações externas, que também é amplificada pelos modos. A
    incerteza do FIR cresce onde a saída tem mais ruído em relação à entrada.
  - Nas ressonâncias modeladas, o erro de compressão fica 9 a 22 dB abaixo do
    piso.
- **Entre as ressonâncias** (20, 60, 120 Hz), o erro fica no nível do piso
  (±2 dB). Ali a compressão não é distinguível do ruído.
- **Acima do piso, em dois pontos:**
  1. **176 Hz:** ressonância fraca que não é modelada com r = 6. Em F, as duas SVDs
     ficam 6–7 dB acima do piso; em S, só a conjunta (5 dB).
  2. **5 Hz no *feedback*, SVD individual:** −7,0 dB contra um piso de −15,0 dB.
     - Como o modo de 5 Hz é fraco em F, a SVD individual de F com r = 6 o
       representa só em parte. Ela usa parte das 6 direções para a ressonância de
       ~92 Hz, o que é coerente com os ângulos principais da Seção 5.
     - A SVD conjunta não tem esse problema (−17,5 dB), porque as bases comuns
       recebem o modo de 5 Hz do caminho secundário, onde ele é forte.

## 7. Testes complementares (não adotados)

Esses testes foram feitos para entender a 4ª ressonância. **A configuração
adotada continua r = 6.**

**4 modos (r = 8 nos dois métodos).**

| | Erro coef. S / F | NMSE S / F | Coeficientes |
|---|---|---|---|
| SVD individual, r = 8 | 0,097 / 0,099 | −9,14 / −9,45 dB | 2780 |
| SVD conjunta, r = 8 | 0,109 / 0,115 | −9,14 / −9,41 dB | 1524 |

- **Individual:** o 4º modo reduz o erro dos coeficientes em cerca de 1,7 dB.
- **Conjunta:** ganha pouco, porque a 4ª ressonância está em frequências diferentes
  em S e F, e as bases comuns não conseguem acomodar as duas com só 2 ramos extras.
- **NMSE da saída:** quase não muda (≤ 0,07 dB), porque o modo é fraco.

**SVD conjunta com mais ramos (r = 10).** Contando 3 modos comuns mais 1 próprio de
cada caminho, a SVD conjunta com r = 10 chegou a:

- erro dos coeficientes de 0,100 / 0,104;
- NMSE de −9,14 / −9,44 dB, praticamente igual ao da individual com r = 8;
- 1942 coeficientes (−30 % em relação à individual com r = 8);
- 7342 operações (+32 %).

Ou seja, a SVD conjunta consegue se adaptar a polos não compartilhados, desde que
receba ramos extras para eles. A regra de posto proposta para isso (2 × número de
modos da união dos dois caminhos) **não foi aprovada**, e a metodologia mantém
r = 2 × modos.

## 8. Conclusões

1. A SVD conjunta funciona com os dados reais. Com r = 6, ela mantém a qualidade
   da SVD individual na saída prevista e usa quase metade dos coeficientes
   (92,3 % de compressão contra o FIR).
2. A estrutura de 2 valores singulares por modo, base da regra r = 2 × modos, se
   confirma nos dados reais (matriz de Hankel, Seção 4).
3. Na prática, a *head* precisa de cerca de 6 amostras, e não de 2 como na
   simulação. O efeito no erro, porém, é pequeno.
4. O erro das duas compressões fica abaixo do piso de ruído da identificação na
   energia total (folga de 2,2 a 3,9 dB). Nas ressonâncias modeladas, fica bem
   abaixo dele. Em 5 Hz no *feedback*, a SVD conjunta representa o modo melhor
   que a individual.
5. O comprimento de 5 % de acomodação dado pela meia potência não é confiável
   neste ensaio, porque é limitado pela resolução da FFT no modo de 5 Hz. O
   comprimento foi definido pelos 5 % do segundo modo (32 Hz), N = 7246, com o
   modo de 5 Hz truncado.

## 9. Limitações e pontos a verificar

- **Ressonância perto de 92–94 Hz:** ela aparece em frequências diferentes em S
  e F. Falta verificar a origem física, por exemplo um modo de torção ou dois
  modos próximos.
- **Ressonância de 176 Hz:** não é modelada com r = 6, e o erro ali fica acima do
  piso.
- **Piso de ruído:** a explicação para o piso subir nas ressonâncias (perturbações
  externas amplificadas pelos modos) não foi verificada. Uma gravação com o
  atuador desligado permitiria checá-la.
- **Modo de 5 Hz:** ele não se acomoda dentro dos 7246 coeficientes. Esse é um erro
  de truncamento do próprio FIR, comum às três implementações.

## Referências

- Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf
  (`\cite{Jalmby2024}`): PDF p. 4, Eq. (9); p. 851 (PDF p. 2), Sec. II.
- Artigos/Signal_Processing/Adaptive_Filtering.pdf (`\cite{Diniz2013}`): p. 92, Eq. (3.49); p. 603, Eq. (15.52).
- Artigos/Signal_Processing/SSA_for_time_series.pdf (`\cite{Golyandina2013}`): p. 12–13, Sec. 2.1.1, Eq. (2.4).
