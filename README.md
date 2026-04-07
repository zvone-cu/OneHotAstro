# OneHotAstro - astrološko predviđanje profesije putem neuronskih mreža


OneHotAstro je projekt "strojnog" učenja putem modeliranja neuralnih mreža koji se naslanja na pretpostavci da postoji odrđena korelacija između astroloških položaja planeta i zanimanja osoba. 


## Metodologija

### Skup podataka
Kao ulazni skup podataka uzima položaje 10 tradicionalnih astroloških "planeta" u nekom od 12 znakova zodijaka.  Treniranje se odvija na skupu podataka o rođenju i zanimanju **750 pojedinaca** pohranjenih u datoteci `data/TRAIN_DATA.HOR`; ona međutim nije uključena u ovaj javni repozitorij radi zaštite privatnosti podataka, već je dostupan samo konačni rezultat postupka treniranja , tj. **.keras**  model, lociran u folderu `models`    
Struktura ulaznih podataka `data/TRAIN_DATA.HOR` je inače potpuno jednaka strukturi testnog primjera danog u fajlu `data/TEST_DATA.HOR`, a obje odgovaraju strukturi podataka baze koju koristi program za izradu horoskopa ZvzWin od ovog autora, kojeg možete pogledati na [ZvzWin](https://gitlab.com/zvone.cu/zvzwin)   
Tako možete i sami utrenirati vlastiti model ako skupite dovoljno veliki broj natalnih podataka (minimalno 1000>), samo kopirajte vlastitu bazu BAZA.HOR s vaše ZvzWin aplikacije u folder pod imenom `data/TRAIN_DATA.HOR` i pokrenite `train.py` program;  vodite računa da će svako pokretanje train.py pregaziti postojeći generirani model, koji ponekad može biti i bolji nego novokreirani.   

### Obrada podataka 
Model uzima zodijačke položaje (znak) 10 planeta: Sunce, Mjesec, Merkur, Venera, Mars, Jupiter, Saturn, Uran, Neptun i Pluton.
Kako bi ovi podaci bili prikladni za neuronsku mrežu, koristi se **One-Hot kodiranje**.
- Položaj svakog planeta predstavljen je binarnim vektorom od 12 elemenata (jedan za svaki znak zodijaka) gdje je aktivan samo onaj ulaz koji odgovara znaku zodijaka, dok su svi ostali na vrijednsoti 0.
- Ukupni ulazni neuralni sloj za jednu osobu je 120 čvorova (10 planeta × 12 znakova).

![Arhitektura neuronske mreže](nn1.png)

### Arhitektura neuronske mreže
train.py koristi model tzv. "Deep Sequential Multi-Layer Perceptron" (MLP) tip neuralne mreže za klasifikaciju u više klasa; modeliran je pomoću Keras/TensorFlow python paketa.
- **Ulazni sloj:** 120 čvorova (one-hot kodirani položaji 10 planeta i 12 zodijačkih znakova ).    
Ulazi su ponderirani u omjeru 4:1, tako da njihov značaj opada od sunca prema sporom plutonu koji više utječe generacijski
- **Unutarnji slojevi:**:
- Sloj 1: 256 neurona, ReLU aktivacija, 30% random dropout.
- Sloj 2: 512 neurona, ReLU aktivacija, 35% random dropout.
- Sloj 3: 512 neurona, ReLU aktivacija, 25% random dropout.
- Sloj 4: 256 neurona, ReLU aktivacija, 20% random dropout.
- Sloj 5: 128 neurona, ReLU aktivacija.    
Napomena: Svi gusti slojevi koriste inicijalizaciju težina random_normal 

- **Izlazni sloj:** Softmax aktivacijski sloj s 15 neurona, gdje svaki izlaz daje raspodjelu vjerojatnosti za jedno od 15 zanimanja.  Ukupna vjerojatnost svih izlaza je 1 (100%).   
**Profesije** koje su obuhvaćene modelom su : **arhitekt, filozof, foto-model, - glumac, kompozitor, pjesnik, pjevač, političar, porno-glumac, režiser, slikar, sportaš, tv-voditelj, vojnik, znanstvenik**


### Postupak treniranja
- 750 ukupno ulaznih podataka podijeljeno je na način **90:10**, **90% za treniranje i 10% za evaluaciju** . 
- Treniranje se radi na **batchevima od 32 zapisa**, što ako se uzme u obzir uk. broj podataka za trenažu 750-75=695/32 daje oko 21 batcheva po epohi. 
- Treniranje prolazi kroz max. 400 **epoha** u kojima se ista navedena metodologija poavlja, a uzima se u obzir epoha koja daje najtočnija predviđanja tijekom procesa evaluacije nad onih 10% izdvojenih podataka
- ukoliko nema vidljivog napretka nakon 15 epoha (parametar **patience**) , treniranje se zaustavlja
- U svakoj epohi nasumično se određeni postotak neuronskih veza (parametar **Dropout**) randomizira kako bi se NN omogućilo da ne zapadne u "overfit" . 
- Primjer izvještaja treniranja sa odrađenih 38 epoha i dostignutom točnošču predviđanja na 10% evaluacijskih podataka **od 40% , što je skoro 1 red veličine (10x) više od slučajog pogađanja** (1/15=6.7%)
```
Epoch 1/400
21/22 ━━━━━━━━━━━━━━━━━━━━ 0s 12ms/step - accuracy: 0.1679 - loss: 2.5446   
Epoch 1: val_accuracy improved from None to 0.20000, saving model to models/Astrolog1_best_zodiac_v1.keras

Epoch 1: finished saving model to models/Astrolog1_best_zodiac_v1.keras
22/22 ━━━━━━━━━━━━━━━━━━━━ 3s 35ms/step - accuracy: 0.2259 - loss: 2.4205 - val_accuracy: 0.2000 - val_loss: 2.2232
Epoch 2/400
21/22 ━━━━━━━━━━━━━━━━━━━━ 0s 12ms/step - accuracy: 0.2562 - loss: 2.2482
Epoch 2: val_accuracy did not improve from 0.20000
22/22 ━━━━━━━━━━━━━━━━━━━━ 0s 17ms/step - accuracy: 0.2407 - loss: 2.2760 - val_accuracy: 0.2000 - val_loss: 2.2272
...
...
Epoch 29/400
21/22 ━━━━━━━━━━━━━━━━━━━━ 0s 12ms/step - accuracy: 0.9345 - loss: 0.2115
Epoch 29: val_accuracy did not improve from 0.40000
22/22 ━━━━━━━━━━━━━━━━━━━━ 0s 17ms/step - accuracy: 0.9287 - loss: 0.2096 - val_accuracy: 0.3467 - val_loss: 4.3091
Epoch 30/400
21/22 ━━━━━━━━━━━━━━━━━━━━ 0s 12ms/step - accuracy: 0.9276 - loss: 0.2283
Epoch 30: val_accuracy did not improve from 0.40000
22/22 ━━━━━━━━━━━━━━━━━━━━ 0s 16ms/step - accuracy: 0.9198 - loss: 0.2476 - val_accuracy: 0.3467 - val_loss: 4.3192
3/3 ━━━━━━━━━━━━━━━━━━━━ 0s 18ms/step - accuracy: 0.4000 - loss: 3.0068

Evaluation Scores: Loss, Accuracy = [3.0067710876464844, 0.4000000059604645]
3/3 ━━━━━━━━━━━━━━━━━━━━ 0s 52ms/step 

```


## Korištena tehnologija
- ​​**Python 3.12+**
- **TensorFlow 2.18+ / Keras 3.x**
- **NumPy** 
- instalacija neovisna o operativnom sustavu
- Preporučen IDE: VS Code

## Struktura projekta
- `trainer/`
- `use.py`: Glavna skripta za predviđanje ; koristi utrenirani model .keras tipa u  folderu `/models`
- `train.py`: Skripta za treniranje modela, u slučaju da ga opskrbite svojim TRAIN_DATA.HOR skupom podataka kako je opisano u uvodnom dijelu
- `statistic/`
- `statistic.py`: Skripta kreira statistički izvještaj o distribuciji 10 planeta kroz znakove zodijaka ovisno o pojedinim skupinama zanimanja u svrhu statističke evaluacije pretpostavke o povezanosti "astroloških" faktora s odabirom zanimanja; Po želji, program uz tekst report može generirati i .png grafove za pojedine planete  (u folderu `reports/statistic`;  priloženi grafovi su generirani obradom baze na kojoj je treniran priloženi .keras model)
- `models/`
- `Astrolog1_best_zodiac_v1.keras`: dostupni trenirani model od strane autora na osnovu 750 rođendana javnih osoba
- `profession_labels.npy`: pomoćni fajl koji dinamički mapira nazive profesija pronađene u podacima
- `data/`
- `TRAIN_DATA.HOR`: Zbirka trenažnih podataka (obrisana iz razloga kao što je objašnjeno u uvodu), možete je rekreirati vlastitim podacima    
- `TEST_DATA.HOR`: Zbirka testnih slučajeva 


## Instalacija i postavljanje

### 1. Izradite virtualno okruženje
Preporučuje se korištenje virtualnog okruženja za upravljanje ovisnostima.
```bash

# Izradite okruženje u mapi projekta; koristite python gore v.3.13.12
python -m venv venv

# Aktivirajte okruženje
# Na Windowsima:
venv\Scripts\activate ili venv\Scripts\activate.bat
# Na Linuxu/macOS-u:
source venv/bin/activate

# Instalirajte ovisnosti
pip install -r venv.txt
```

## Kako koristiti model 

Za korištenje dostupnog treniranog modela na testnom skupu podataka u fajlu data/TEST_DATA.HOR:

1. Provjerite je li vaše virtualno okruženje aktivirano. Ako nije, pokrenite activate skriptu unutar venv foldera:
```bash
# Aktivirajte okruženje
# Na Windowsima:
venv\Scripts\activate ili venv\Scripts\activate.bat
# Na Linuxu/macOS-u:
source venv/bin/activate
```

2. Pokrenite skriptu `use.py` iz **korijenskog direktorija projekta**:
```bash
python trainer/use.py
```

Skripta će ispisati modelom predviđene vjerojatnosti pojedine profesije za svaku osobu u testnoj datoteci data/TEST_DATA.HOR .    
Kao test primjer dani su podaci 2 poznata pisca, i njihovi rezultati , koji možda znače da bi bili još bolji glumci ili pjevači nego što su pisci, što je doduše teško za povjerovat:    
```
Predicted rezults for:
Name: Thomas_Bernhard, Best fit Index: 7, Best fit Label: političar, Probability: 0.7437777519
Name: Svetislav_Basara, Best fit Index: 3, Best fit Label: glumac, Probability: 0.9657484889
```


## Licenca
Ovaj projekt licenciran je pod **Creative Commons Attribution-NoDerivs 4.0 International (CC BY-ND 4.0)**.
Za pregled kopije ove licence posjetite [http://creativecommons.org/licenses/by-nd/4.0/](http://creativecommons.org/licenses/by-nd/4.0/).
