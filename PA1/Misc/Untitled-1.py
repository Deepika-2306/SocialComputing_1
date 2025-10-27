class SegModel(Model):
    def __init__(self, N, w, h, d, stype, strategy):
        super().__init__()
        self.acount = N
        self.grid = MultiGrid(w, h, True) #Creating a multi-grid
        self.schedule = RandomActivation(self) # Scheduler to activate agents randomly
        self.running = True
        # Creating agents
        for i in range(self.acount):
            if i < N//2:
                atype = 'Red'
            else:
                atype = 'Blue'
            tlevel = self.allocateT(stype)
            agent = SegAgent(i, self, atype, tlevel, strategy)
            x = self.random.randrange(self.grid.width)
            y = self.random.randrange(self.grid.height)
            self.grid.place_agent(agent, (x, y))
            self.schedule.add(agent)

        # Setting up data collection
        self.datacollector = DataCollector(
            {
                "Average Satisfaction": lambda m: self.avg_satisfaction(),
                "Homophily": lambda m: self.homophily(),
                "Edge Satisfaction": lambda m: self.position_satisfaction('edge'),
                "Corner Satisfaction": lambda m: self.position_satisfaction('corner'),
                "Center Satisfaction": lambda m: self.position_satisfaction('center')
            }
        )

    def posdiv(self, postype): # Calculates the average diversity for edge, corner, and center agents
        divscores = []
        for agent in self.schedule.agents:
            if agent.postype == postype:
                neighbors = self.grid.get_neighbors(agent.pos, moore=True, include_center=False)
                if len(neighbors)>0:
                    sametype = 0
                    for n in neighbors:
                        if n.atype == self.atype:
                            sametype+= 1
                    div = (len(neighbors) - sametype) / len(neighbors)
                    divscores.append(div)
        if len(divscores)>0:
            avgdiv= sum(divscores) / len(divscores)
        else:
            avgdiv = 0
        return avgdiv

    def posmoves(self, postype): # Calculates the average number of moves for edge, corner, and center agents
        moves = []
        for agent in self.schedule.agents:
            if agent.postype == postype:
                moves.append(agent.moves)
        if len(moves)>0:
            avg_moves = sum(moves) / len(moves)
        else:
            avg_moves = 0
        return avg_moves


    def allocateT(self, stype): #Allocates tolerance levels based on the society type.
        if stype == 'Tolerant':
            return self.random.choices(['Light', 'Pale', 'Dark'], weights=[50, 25, 25])[0]
        elif stype == 'Neutral':
            return self.random.choices(['Pale', 'Light', 'Dark'], weights=[50, 25, 25])[0]
        else:  
            return self.random.choices(['Dark', 'Light', 'Pale'], weights=[50, 25, 25])[0]

    def possat(self, postype): #Calculates the average satisfaction for agents based on their position type.
        satscores = []
        for a in self.schedule.agents:
            if a.postype == postype:
                satscores.append(a.satisfied())
        if len(satscores)>0:
            avgsat = sum(satscores) / len(satscores)
        else:
            avgsat = 0
        return avgsat

    def step(self): 
        self.datacollector.collect(self)
        self.schedule.step()
        for agent in self.schedule.agents:
            if not agent.satisfied():
                self.running = True
                return
        self.running = False

    def homotype(self):
        # Calculate homophily for each type
        types = set(agent.atype for agent in self.schedule.agents)
        homotype = {}
        
        for atype in types:
            divscores = []
            for a in self.schedule.agents:
                if a.atype == atype:
                    neighbors = self.grid.get_neighbors(a.pos, moore=True, include_center=False)
                    if len(neighbors)>0:
                        sametype = 0
                        for n in neighbors:
                            if n.atype == a.atype:
                                sametype+= 1
                        div = (len(neighbors) - sametype) / len(neighbors)
                        divscores.append(div)
            
            if divscores:
                homotype[atype] = sum(divscores) / len(divscores)
            else:
                homotype[atype] = 0
        
        return homotype

    def homosubtype(self):
        # Calculate homophily for each subtype
        subtypes = set(agent.tlevel for agent in self.schedule.agents)
        homosubtype = {}
        
        for stype in subtypes:
            divscores = []
            for a in self.schedule.agents:
                if a.tlevel == stype:
                    neighbors = self.grid.get_neighbors(a.pos, moore=True, include_center=False)
                    if len(neighbors)>0:
                        samesubtype = 0
                        for n in neighbors:
                            if n.tlevel == a.tlevel:
                                samesubtype+= 1
                        div = (len(neighbors) - samesubtype) / len(neighbors)
                        divscores.append(div)
            if divscores:
                homosubtype[stype] = sum(divscores) / len(divscores)
            else:
                homosubtype[stype] = 0
        
        return homosubtype

    def homophily(self): #Calculates the homophily in the model.
        divtypes = []
        for a in self.schedule.agents:
            neighbors = self.grid.get_neighbors(a.pos, moore=True, include_center=False)
            if len(neighbors)>0:
                sametype = 0
                for n in neighbors:
                    if n.atype == a.atype:
                        sametype += 1

                div = (len(neighbors) - sametype) / len(neighbors) 
                divtypes.append(div)
                
        if divtypes:
            homo = sum(divtypes) / len(divtypes)
        else:
            homo = 0
                
        return homo

    def avgsat(self): #Calculates the average satisfaction of all agents.
        satscores = []
        for a in self.schedule.agents:
            satscores.append(a.satisfied())
        if len(satscores)>0:
            avgsat = sum(satscores) / len(satscores)
        else:
            avgsat = 0
        return avgsat

    def plotg(self, title="State"):

      color_map = {
            ('Red', 'Light'): [1, 0.6, 0.6],  # Light Red
            ('Red', 'Pale'): [1, 0.2, 0.2],   # Pale Red
            ('Red', 'Dark'): [0.6, 0, 0],     # Dark Red
            ('Blue', 'Light'): [0.6, 0.6, 1], # Light Blue
            ('Blue', 'Pale'): [0.2, 0.2, 1],  # Pale Blue
            ('Blue', 'Dark'): [0, 0, 0.6],    # Dark Blue
            'Empty': [1, 1, 1]                # Empty cells
        }
      grid_data = np.ones((self.grid.width, self.grid.height, 3))
      for (content, (x, y)) in self.grid.coord_iter():
            if content:
                agent = content[0]
                color = color_map.get((agent.atype, agent.tlevel), [0, 0, 0])
                grid_data[x, y] = color
            else:
                grid_data[x, y] = color_map['Empty']

      plt.imshow(grid_data)
      plt.title(title)
      plt.show()
    
