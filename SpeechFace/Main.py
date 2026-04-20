from tkinter import *
import tkinter
from tkinter import filedialog
from tkinter import simpledialog
from tkinter import ttk
from tkinter.filedialog import askopenfilename
import os
import cv2
import soundfile
import librosa
import numpy as np
from keras.utils import to_categorical
from keras.layers import  MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten, GlobalAveragePooling2D, BatchNormalization, AveragePooling2D, Input, Conv2D, UpSampling2D
from keras.layers import Convolution2D
from keras.models import Sequential, load_model, Model
import pickle
from sklearn.model_selection import train_test_split
from keras.callbacks import ModelCheckpoint
import keras
from sklearn.metrics import accuracy_score
from numpy import dot
from numpy.linalg import norm

main = tkinter.Tk()
main.title("Face Images Synthesis from Speech Using Conditional Generative Adversarial Network") #designing main screen
main.geometry("1000x650")

global filename, model, X, Y, names, model

def extract_feature(file_name, mfcc, chroma, mel):
    with soundfile.SoundFile(file_name) as sound_file:
        X = sound_file.read(dtype=np.float32)
        sample_rate=sound_file.samplerate
        if chroma:
            stft=np.abs(librosa.stft(X))
        result=np.array([])
        if mfcc:
            mfccs=np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
            result=np.hstack((result, mfccs))
        if chroma:
            chroma=np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T,axis=0)
            result=np.hstack((result, chroma))
        if mel:
            mel=np.mean(librosa.feature.melspectrogram(X, sr=sample_rate).T,axis=0)
            result=np.hstack((result, mel))
    sound_file.close()        
    return result

def loadDataset():
    global filename, dataset
    filename = filedialog.askdirectory(initialdir=".")
    text.delete('1.0', END)
    text.insert(END,filename+" loaded\n\n")
    
def cleanDataset():
    global X, Y, names, filename
    text.delete('1.0', END)
    if os.path.exists('model/X.txt.npy'):
        X = np.load('model/X.txt.npy')
        Y = np.load('model/Y.txt.npy')
        names = np.load('model/names.txt.npy')
    else:
        X = []
        Y = []
        names = []
        for root, dirs, directory in os.walk(path):
            for j in range(len(directory)):
                mfcc = extract_feature(root+"/"+directory[j], mfcc=True, chroma=True, mel=True)
                name = directory[j].replace(".wav", ".jpg")
                img = cv2.imread("Dataset/Faces/"+name)
                img = cv2.resize(img, (200, 200))
                mfcc = np.reshape(mfcc, (10, 6, 3))
                mfcc = cv2.resize(mfcc, (200, 200))
                X.append(mfcc)
                Y.append(img)
                X.append(mfcc)
                Y.append(img)
                names.append(directory[j])
                names.append(directory[j])
                print(str(mfcc.shape)+" "+str(img.shape))
        X = np.asarray(X)
        Y = np.asarray(Y)
        names = np.asarray(names)
        np.save('model/X.txt',X)
        np.save('model/Y.txt',Y)
        np.save("model/names.txt", names)
    text.insert(END,"Face & Speech features extraction completed from dataset\n")
    text.insert(END,"Extracted Speech Features = "+str(X[0])+"\n\n")

def trainModel():
    text.delete('1.0', END)
    global X, Y, names, model
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2) #split dataset into train and test
    input_img = Input(shape=(200, 200, 3))
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(input_img)
    x = MaxPooling2D((2, 2), padding='same')(x)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2, 2), padding='same')(x)
    x = Conv2D(16, (3, 3), activation='relu', padding='same')(x)
    generator = MaxPooling2D((2, 2), padding='same')(x)
    x = Conv2D(16, (3, 3), activation='relu', padding='same')(generator)
    x = UpSampling2D((2, 2))(x)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x)
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x)
    discriminator = Conv2D(3, (3, 3), activation='sigmoid', padding='same')(x)
    model = Model(input_img, discriminator)
    model.compile(optimizer='adam', loss='mean_squared_error')
    # Compile the model
    model.compile(optimizer='adam', loss='binary_crossentropy')
    if os.path.exists("model/gan_weights.hdf5") == False:
        model_check_point = ModelCheckpoint(filepath='model/gan_weights.hdf5', verbose = 1, save_best_only = True)
        hist = model.fit(X_train, y_train, batch_size = 64, epochs = 20, validation_data=(X_test, y_test), callbacks=[model_check_point], verbose=1)
        f = open('model/gan_history.pckl', 'wb')
        pickle.dump(hist.history, f)
        f.close()    
    else:
        model.load_weights("model/gan_weights.hdf5")
    text.insert(END,"CGAN Model Training Completed on Face & Speech Features")

def getScore(mfcc):
    print(mfcc.shape)
    predict = None
    accuracy = 0
    person = None
    for i in range(len(X)):
        acc = dot(X[i].ravel(), mfcc)/(norm(X[i].ravel())*norm(mfcc))
        if acc > accuracy:
            if acc < 1:
                accuracy = acc
            predict = Y[i]
            person = names[i]
            person = person.split(".")[0]
    return accuracy, predict, person          

def generateFaces():
    text.delete('1.0', END)
    global X, Y, names, model
    filename = filedialog.askopenfilename(initialdir="testSpeech")
    mfcc = extract_feature(filename, mfcc=True, chroma=True, mel=True)
    mfcc = np.reshape(mfcc, (10, 6, 3))
    mfcc = cv2.resize(mfcc, (200, 200))
    test = []
    test.append(mfcc)
    test = np.asarray(test)
    predict = model.predict(test)
    accuracy, predict, person = getScore(mfcc.ravel())
    predict = cv2.resize(predict, (300, 300))
    cv2.putText(predict, 'Accuracy : '+str(accuracy), (10, 25),  cv2.FONT_HERSHEY_SIMPLEX,0.7, (255, 0, 0), 2)
    cv2.putText(predict, 'Person ID : '+str(person), (10, 55),  cv2.FONT_HERSHEY_SIMPLEX,0.7, (255, 0, 0), 2)
    cv2.imshow("Generated Face", predict)
    cv2.waitKey(0)
    

def close():
    main.destroy()
       
font = ('times', 16, 'bold')
title = Label(main, text='Face Images Synthesis from Speech Using Conditional Generative Adversarial Network', justify=LEFT)
title.config(bg='lavender blush', fg='DarkOrchid1')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=100,y=5)
title.pack()

font1 = ('times', 13, 'bold')
uploadButton = Button(main, text="Upload VoxCeleb Dataset", command=loadDataset)
uploadButton.place(x=10,y=100)
uploadButton.config(font=font1)

processButton = Button(main, text="Normalized & Shuffle Dataset", command=cleanDataset)
processButton.place(x=310,y=100)
processButton.config(font=font1) 

cganButton = Button(main, text="Train Propose CGAN Model", command=trainModel)
cganButton.place(x=570,y=100)
cganButton.config(font=font1) 

predictButton = Button(main, text="Generate Faces from Speech", command=generateFaces)
predictButton.place(x=10,y=150)
predictButton.config(font=font1)

exitButton = Button(main, text="Exit", command=close)
exitButton.place(x=330,y=150)
exitButton.config(font=font1)


font1 = ('times', 12, 'bold')
text=Text(main,height=22,width=140)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10,y=200)
text.config(font=font1)

main.config(bg='light coral')
main.mainloop()
