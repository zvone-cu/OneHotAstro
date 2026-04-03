# Astrolog - Predviđanje profesije putem neuronskih mreža


Astrolog je projekt dubokog učenja koji se nalanja na pretpostavku da postoji odrđena korelacija između astroloških položaja planeta i zanimanja neke osobe. Kao ulazni skup podataka uzima položaje 10 tradicionalnih astroloških "planeta" u nekom od 12 znakova zodijaka.  


## Metodologija

### Skup podataka
Model je treniran na kuriranoj bazi podataka od **750 pojedinaca** čiji su podaci o rođenju i potvrđena zanimanja zabilježeni u datoteci `TRAIN_DATA.HOR`; ona međutim nije uključena u javni repozitorij radi zaštite privatnosti podataka, već je dostupan samo konačni proizvod postupka treniranja , tj. .keras  model, lociran u folderu `models`    
Sama struktura ulaznih podataka inače je jednaka strukturi testnog primjera danog u fajlu `data/TEST_DATA.HOR`, a obje odgovaraju i strukturi podataka baze koju koristi program za izradu horoskopa ZvzWin od ovog autora, kojeg možete pogledati na [ZvzWin](https://gitlab.com/zvone.cu/zvzwin)   
Tako možete i sami utrenirati vlastiti model ako skupite dovoljno veliki broj natalnih podataka (minimalno 10000>), samo kopirajte vlastitu bazu BAZA.HOR s ZvzWin u folder kao `data/TRAIN_DATA.HOR` i pokrenite `train.py` program;  samo vodite računa da će svako pokretanje train.py pregaziti postojeći model, koji ponekad može biti i bolji nego novokreirani.   

### Unos podataka 
Model uzima zodijačke položaje (znak) 10 planeta: Sunce, Mjesec, Merkur, Venera, Mars, Jupiter, Saturn, Uran, Neptun i Pluton.
Kako bi ovi podaci bili prikladni za neuronsku mrežu, koristi se **One-Hot kodiranje**.
- Položaj svakog planeta predstavljen je binarnim vektorom od 12 elemenata (jedan za svaki znak zodijaka).
- Ukupni ulazni neuralni sloj za jednu osobu je 120 čvorova (10 planeta × 12 znakova).



### Arhitektura neuronske mreže
Projekt koristi sekvencijalnu neuronsku mrežu izgrađenu s Keras/TensorFlow:
- **Ulazni sloj:** 120 čvorova (jednokratno kodirani položaji planeta).
- **Skriveni slojevi:** Višestruki gusti (potpuno povezani) slojevi s ReLU aktivacijom za hvatanje nelinearnih odnosa (prikaz na slici) 
- **Izlazni sloj:** Softmax aktivacijski sloj, gdje svaki čvor predstavlja određeno zanimanje. Izlaz daje raspodjelu vjerojatnosti za sva moguća zanimanja.  
- Profesije koje su obuhvaćene ovim modelom su 

![Arhitektura neuronske mreže](nn1.png)



### Postupak treniranja
- 750 ukupno ulaznih podataka dijeli se na **90:10**, **90% za treniranje i 10% za evaluaciju** treniranog. 
- Treniranje se radi na **batchevima od 32 zapisa**, što ako se uzme u obzir uk. broj podataka za trenažu 750-75=695/32 daje oko 21 batcheva po epohi. 
- Treniranje prolazi kroz max. 400 **epoha** u kojima se ista navedena metodologija poavlja, a uzima se u obzir model koji daje najtočnija predviđanja tijekom procesa evaluacije nad onih 10& izdvojenih podataka
- ukoliko nema vidljivog napretka nakon 15 epoha (parametar **patience**) , treniranje se zaustavlja
- U svakoj epohi nasumično 30-tak % neuronskih veza (parametar **Dropout**)se randomizira kako bi se NN omogućilo da ne zapadne u "ćorsokak" tj. lokalni minimum loss-a koji je veći od idealnog. 




## Tehnološki paket
- ​​**Python 3.12+**
- **TensorFlow 2.18+ / Keras 3.x**
- **NumPy** (Manipulacija podacima)
- Mogućnost pokretanja neovisno o operativnom sustavu

## Struktura projekta
- `trainer/`
- `use.py`: Glavna skripta za izvođenje predviđanja pomoću utreniranog modela.
- `train.py`: Skript za treniranje modela, u slučaju da ga opskrbite svojim TRAIN_DATA.HOR skupom podataka kako je opisano u uvodnom dijelu
- `models/`
- `Astrolog1_best_zodiac_v1.keras`: trenirani model od strane autora na osnovu 750 rođendana javnih osoba
- `profession_labels.npy`: pomoćni fajl koji mapira naziva profesija pronađene u podacima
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

## Licenca
Ovaj projekt licenciran je pod **Creative Commons Attribution-NoDerivs 4.0 International (CC BY-ND 4.0)**.
Za pregled kopije ove licence posjetite [http://creativecommons.org/licenses/by-nd/4.0/](http://creativecommons.org/licenses/by-nd/4.0/).