
class SegAgent(Agent):
    def __init__(self, unique_id, model, atype, tlevel, strategy):
        super().__init__(unique_id, model)
        self.atype = atype # Type of agent ('Red' or 'Blue')
        self.tlevel = tlevel # Tolerance level ('Light', 'Pale', 'Dark')
        self.satisfy = False # Whether the agent is satisfied
        self.strategy = strategy # Movement strategy
        self.moves = 0 # Number of moves the agent has made
        self.postype = None # Position type ('corner', 'edge', 'center')

    def getpostype(self): # It determines if the agent is at a corner, edge, or center of the grid.
        x, y = self.pos
        if (x == 0 or x == self.model.grid.width - 1) and (y == 0 or y == self.model.grid.height - 1):
            return 'corner'
        elif x == 0 or x == self.model.grid.width - 1 or y == 0 or y == self.model.grid.height - 1:
            return 'edge'
        else:
            return 'center'

    def step(self): # Defines what the agent does in each step of the simulation.
        if self.postype is None:
            self.postype = self.getpostype()  
        if not self.satisfied(): #checks the agent satisfaction, moves the agent based on its strategy if not satisfied
            self.move()
        else:
            self.satisfy = True

    def satisfied(self, div=None): #Checks if the agent is satisfied based on the number of neighboring agents that are of a different type.
        neighbors = self.model.grid.get_neighbors(self.pos, moore=True, include_center=False)
        if not neighbors:
            return True

        if div is None:
            sametype = len([n for n in neighbors if n.atype == self.atype])
            div = (len(neighbors) - sametype) / len(neighbors) # diversity in the neighborhood

      #satisfaction is determined based on the tolerance level.
        if self.tlevel == 'Light': 
            return div <= 0.75
        elif self.tlevel == 'Pale':
            return div <= 0.50
        elif self.tlevel == 'Dark':
            return div <= 0.25


    def move(self): #get the movement strategy of the agent.
        if self.strategy == 'random':
            self.move_random()
        elif self.strategy == 'higher_satisfaction':
            self.move_random_high_satisfaction()
        elif self.strategy == 'nearest_higher_satisfaction':
            self.move_nearest_high_satisfaction()

    def move_random(self): #moves the agent to a random empty cell.
        emptycell = []
        for c in self.model.grid.empties:
            emptycell.append(c)
        if len(emptycell)>0:
            newpos = self.random.choice(emptycell)
            self.model.grid.move_agent(self, newpos)
            self.moves += 1 

    def move_random_high_satisfaction(self):#moves the agent to a random cell that has higher satisfaction.
        emptycell = []
        for c in self.model.grid.empties:
            emptycell.append(c)
        viablemoves = []
        for c in emptycell:
            neighbors = self.model.grid.get_neighbors(c, moore=True, include_center=False)
            if len(neighbors)>0:
                sametype = 0
                for n in neighbors: 
                    if n.atype == self.atype:
                        sametype+= 1
                div = (len(neighbors) - sametype) / len(neighbors)
                if self.satisfied(div):
                    viablemoves.append(c)
        
        if len(viablemoves)>0:
            newpos = self.random.choice(viablemoves)
            self.model.grid.move_agent(self, newpos)
            self.moves += 1

    def move_nearest_high_satisfaction(self): #moves the agent to the nearest cell that has higher satisfaction.
        emptycell = []
        for c in self.model.grid.empties:
            emptycell.append(c)
        viablemoves = []
        for c in emptycell:
            neighbors = self.model.grid.get_neighbors(c, moore=True, include_center=False)
            if len(neighbors)>0:
                sametype = 0
                for n in neighbors:
                    if n.atype == self.atype:
                        sametype+= 1
                div = (len(neighbors) - sametype) / len(neighbors)
                if self.satisfied(div):
                    dist = self.distance(self.pos, c)
                    viablemoves.append((dist, c))
        
        viablemoves.sort(key=lambda x: x[0])
        
        if len(viablemoves)>0:
            newpos = viablemoves[0][1]
            self.model.grid.move_agent(self, newpos)
            self.moves += 1

    def distance(self, pos1, pos2): #Calculating the Manhattan distance between two points.
        x1, y1 = pos1
        x2, y2 = pos2
        return abs(x1 - x2) + abs(y1 - y2)
