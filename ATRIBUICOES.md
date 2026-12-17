# Atribuições e recursos externos

O código de autoria de Daniel Luiz A. Marques é disponibilizado sob MIT,
conforme `LICENSE`. Essa licença não abrange dados ou recursos de terceiros.

## BTC

Referência: Park et al. (2019), *A Bi-Directional Transformer for Musical
Chord Recognition*, https://doi.org/10.5281/zenodo.3527886.
A implementação local utiliza PyTorch e se baseia nos elementos do artigo
e no repositório https://github.com/jayg996/BTC-ISMIR19, distribuído sob MIT,
copyright 2019 Jonggwon Park. Não é uma reprodução bit a bit do programa
original. O aviso abaixo preserva as condições para material eventualmente
derivado desse código; não altera a autoria dos componentes próprios.

MIT License

Copyright (c) 2019 Jonggwon Park

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Partições

Referência: ChordFormer, revisão
`77bec5136503c406e34f223f2c9b013f24c80862`:
https://github.com/mwaseemrandhawa/ChordFormer/tree/77bec5136503c406e34f223f2c9b013f24c80862.
A árvore dessa revisão não contém LICENSE, COPYING ou NOTICE. Não foi
confirmada autorização clara para redistribuir as listas e arquivos originais;
eles não acompanham este repositório. `obter_particoes_acr.py` permite
obtê-los da fonte, verificando os endereços, revisões e hashes em
`configs/fontes-folds-chords1217.json`, incluindo as fontes auxiliares Jiang
et al. e Rowe/Tzanetakis ali identificadas. A licença MIT deste projeto não
concede direitos sobre esses downloads. Respeite as condições dos autores.

A reconstrução das memberships e a quarentena são implementações locais.
O código preserva o RNG 20190326 e a prioridade teste > validação > treino.
`configs/quarentena-chords1217.json` fornece relações conhecidas, não uma
exclusão fixa para todos os folds.

## Dados e dependências

Chords1217: https://huggingface.co/datasets/m-a-p/Chords1217.
O cartão declara CC BY-NC 4.0 e acesso acadêmico condicionado. Fonogramas,
anotações individuais e artefatos derivados restritos não são distribuídos.
A licença do código não autoriza a redistribuição desses materiais.

PyTorch, librosa, mir_eval, NumPy, Pandas, Matplotlib, SoundFile e Jupyter
são dependências instaladas separadamente e conservam suas próprias licenças.
Não são incorporados os fontes dessas bibliotecas.
