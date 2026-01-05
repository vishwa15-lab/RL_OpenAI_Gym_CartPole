import gym
import random
import numpy as np

from keras import backend as K
from keras.models import Sequential
from keras.layers import Dense, Activation, Flatten, Reshape
from keras.optimizers import sgd
from matplotlib import pyplot as plt

replay_size=30
prob_decay_factor=0.99
observe = 100
replay_max_size=50000
replay = []
GAMMA = 0.9
filename = 'cartpole'
Model=False
env = gym.make('CartPole-v0')   #initialize env
space = env.observation_space.shape
input_space = env.observation_space.shape[0]
output_space = env.action_space.n
np.random.seed(123)
env.seed(123)


model = Sequential()
model.add(Flatten(input_shape= (1,) + env.observation_space.shape))
model.add(Dense(16))
model.add(Activation('relu'))
model.add(Dense(16))
model.add(Activation('relu'))
model.add(Dense(16))
model.add(Activation('relu'))
model.add(Dense(output_space))
model.add(Activation('softmax'))
#print(model.summary())
#sgd = SGD(lr=0.01, decay=1e-6, momentum=0.9, nesterov=True)
model.compile(loss='mean_squared_error', optimizer='sgd')

#def train_network():
  #model.fit(observation,batch_size=50, nb_epoch=10, verbose=1)
 # q = model.predict(state, batch_size=1)
#return q
x = np.ndarray(shape=(1, 1, input_space)).astype(K.floatx())
done = False
t=0
i=0

if Model:
  print('loading saved model')
  model.load_weights("cartpolemodel.h5")
else:
  print('train network')
  for episode in range(1000):
    steps=0
    t+=1
    i+= 1
    state = env.reset()
    epsilon = 0.5
    while(steps<100):
      steps+=1
      #env.render()
      x[0,0,:] = state
      if np.random.random() < epsilon:
	#print('Take random action')
	action = env.action_space.sample()
      else:
	#print('Take action through max Q value')
	q_values = model.predict(x, batch_size=10, verbose=1)
	action = q_values.argmax()
      
      state_new, reward, done, _ = env.step(action)
      replay.append((state, action, reward, done, state_new))
    
      if t > observe:
	if len(replay) > replay_max_size:
	  replay.pop(0)
	
      if t > observe and epsilon > 0.01:
	epsilon *=  prob_decay_factor

      if len(replay) >= replay_size:
	X_train = np.ndarray(shape=(replay_size, 1, input_space)).astype(K.floatx())
	Y_train = []
	old_state_m = np.ndarray(shape=(1, 1, input_space)).astype(K.floatx())
	new_state_m = np.ndarray(shape=(1, 1, input_space)).astype(K.floatx())
	minibatch = random.sample(replay, replay_size)
	r=0
	for memory in minibatch:
	  old_state,action_m,reward_m, terminal, new_state=memory
	  old_state_m[0,0,:] = old_state
	  new_state_m[0,0,:] = new_state
	  new_q_values = model.predict(new_state_m,batch_size=1)
	  max_q = np.max(new_q_values)
	  y=np.zeros((1,output_space))
	  if not terminal:
	    update = (reward_m + (GAMMA * max_q))
	  else:
	    update = reward_m
	  y[0][action_m]=update
	  X_train[r,0,:] = old_state
	  Y_train.append(y.reshape(output_space,))
	  r+=1
	
	#X_train = np.array(X_train)
	Y_train = np.array(Y_train)
	#print('Training model')
	state = state_new
	model.fit(X_train, Y_train, batch_size=replay_size, nb_epoch=1, verbose=1)
      
      if done:
	  break  
      
      print("episode = {}, step = {} reward = {}, epsilon = {}, action = {}".format(episode, steps, reward, epsilon, action))  
    
    if episode % 25 == 0:
      model.save_weights('models/' + filename + '-' + str(episode) + '.h5', overwrite=True)
      print("Saving model %s - %d" % (filename, episode))
    
  model.save_weights("cartpolemodel.h5", overwrite=True) 
  Model = True


for i in range(100):
  done=False
  state = np.ndarray(shape=(1, 1, input_space)).astype(K.floatx())
  temp = env.reset()
  steps = 0
  while not done and steps < 100:
    state[0,0,:] = temp
    env.render(mode = 'rgb_array')
    q_values = model.predict(state,batch_size=1)
    action = q_values.argmax()
    temp, _, done, _ = env.step(action)
    steps += 1

